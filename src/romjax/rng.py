"""Reproducible, file-based sampling via jax.random with pydantic validation."""
import functools
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Callable, Generator, Iterable, Literal, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
from jax.typing import ArrayLike
from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, PrivateAttr, TypeAdapter, model_validator

from romjax.compression import Compression
from romjax.operators import UnaryOp
from romjax.random_field import darcy, gaussian_wave_packets, kle
from romjax.tree import ShapeDtypePyTree, is_shape_dtype, pytree_merge
from romjax.typing import CallableModel, DictModel, ThirdPartyType, from_registry, require_type

__all__ = ['Distribution', 'SamplerCallable', 'DistributionCallable', 'DistributionPyTree', 'PyTreeSampler',
           'NearSolutionSampler', 'SolverSampler', 'CompressionSampler', 'gen_keys']


type RelativeScale = tuple[UnaryOp, float]


class SamplerCallable(CallableModel):
    """Take in a random key and return a single pytree sample. May take any kwargs."""

    def __call__(self, key: jaxtyping.Key, **kwargs: dict[str, Any]) -> jaxtyping.PyTree:
        return super().__call__(key, **kwargs)


def uniform(key: jaxtyping.Key, shape=(), dtype=None, minval=0.0, maxval=1.0, *, out_sharding=None):
    """Small wrapper of jax.random.uniform to convert list bounds into arrays."""
    return jax.random.uniform(key, shape=shape, dtype=dtype, minval=jnp.asarray(minval), maxval=jnp.asarray(maxval),
                              out_sharding=out_sharding)


def log_uniform(key: jaxtyping.Key, shape=(), dtype=None, minval=-6.0, maxval=0.0, *, out_sharding=None):
    """Sample values uniformly in log10 space between ``10**minval`` and ``10**maxval``."""
    log10_sample = jax.random.uniform(
        key,
        shape=shape,
        dtype=dtype,
        minval=jnp.asarray(minval),
        maxval=jnp.asarray(maxval),
        out_sharding=out_sharding,
    )
    return jnp.power(jnp.asarray(10, dtype=log10_sample.dtype), log10_sample)


def normal(key: jaxtyping.Key, mean: ArrayLike = 0.0, std: ArrayLike = 1.0, **kwargs) -> ArrayLike:
    """Small wrapper of jax.random.normal to support mean/std args."""
    return jax.random.normal(key, **kwargs) * jnp.asarray(std) + jnp.asarray(mean)


def dirac(key: jaxtyping.Key, value: ArrayLike = 0.0) -> ArrayLike:
    """Just return a constant value as a dirac distribution."""
    return jnp.asarray(value)


def random_eqx_module(
    key: jaxtyping.Key, 
    name: str = None, 
    args: tuple | list = (), 
    kwargs: dict = None,
    default_modules: str | Sequence[str] = "romjax.nn"
) -> eqx.Module:
    """
    Construct a random eqx.Module object using the provided key and class constructor info. The class constructor
    must take `key` as a kwarg in the init method. For compatibility with PyTreeSampler, the returned object should 
    subclass eqx.Module.

    See `ThirdPartyType` for details.
    """
    if name is None:
        raise ValueError("Cannot construct third-party object with empty 'name'.")
    if kwargs is None:
        kwargs = {}
    
    type EquinoxModule = Annotated[
        ThirdPartyType(default_modules=default_modules),
        AfterValidator(functools.partial(require_type, eqx.Module)),
    ]

    kwargs["key"] = key
    ta = TypeAdapter(EquinoxModule)

    return ta.validate_python({"name": name, "args": args, "kwargs": kwargs})


class WeightedSumConfig(DictModel):
    """Configuration for a weighted sum of independent distributions.

    :ivar components: distribution specifications sampled with independent split keys
    :ivar weights: scalar or broadcastable weights, one per component
    """

    components: tuple[Any, ...]
    weights: tuple[ArrayLike, ...] | None = None

    @model_validator(mode="after")
    def _validate_components(self) -> "WeightedSumConfig":
        if not self.components:
            raise ValueError("weighted_sum requires at least one component distribution.")
        components = tuple(
            component if isinstance(component, Distribution) else Distribution.model_validate(component)
            for component in self.components
        )
        if self.weights is None:
            weights = (1.0,) * len(components)
        else:
            weights = self.weights
            if len(weights) != len(components):
                raise ValueError("weighted_sum weights must contain one value per component.")
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "weights", weights)
        return self


def weighted_sum(key: jaxtyping.Key, **config) -> ArrayLike:
    """Sample and add independent component distributions with configurable weights.

    :param key: base JAX random key
    :param config: ``components`` and optional ``weights`` from :class:`WeightedSumConfig`
    :return: weighted component sum
    """
    cfg = WeightedSumConfig(**config)
    keys = jax.random.split(key, len(cfg.components))
    samples = [jnp.asarray(component.sample(subkey)) for component, subkey in zip(cfg.components, keys)]
    reference_shape = samples[0].shape
    if any(sample.shape != reference_shape for sample in samples[1:]):
        raise ValueError("weighted_sum components must return identically shaped fields.")
    return sum(jnp.asarray(weight) * sample for weight, sample in zip(cfg.weights, samples))


_distribution_registry = {
    "uniform": uniform,
    "randint": jax.random.randint,
    "log_uniform": log_uniform,
    "normal": normal,
    "darcy": darcy,
    "gaussian_wave": gaussian_wave_packets,
    "kle": kle,
    "sum": weighted_sum,
    "dirac": dirac,
    "eqx_module": random_eqx_module
}

type DistributionCallable = Annotated[Callable[[jaxtyping.Key], ArrayLike | eqx.Module], 
                                      BeforeValidator(functools.partial(from_registry, _distribution_registry))]
"""Take in a random key and extra options and produce an array of samples."""


class Distribution(CallableModel):
    """Simple class that provides validation for common distributions."""

    callable: DistributionCallable

    @model_validator(mode="before")
    @classmethod
    def _dirac_distribution_from_number(cls, value):
        if isinstance(value, float | int):
            return {"callable": dirac, "value": value}
        return value
    
    def sample(self, key: jaxtyping.Key):  # Just an alias
        return super().__call__(key)


def validate_distribution_pytree(template: jaxtyping.PyTree) -> jaxtyping.PyTree:
    """Validate every leaf in a pytree-like template as a :class:`Distribution`. Leave anything else untouched."""
    if callable(template) or isinstance(template, float | int):
        return Distribution.model_validate(template)
    if isinstance(template, Mapping):
        if "callable" in template:
            return Distribution(**template)
        if "name" in template:
            return Distribution(callable="eqx_module", **template)
        return {key: validate_distribution_pytree(value) for key, value in template.items()}
    if isinstance(template, tuple):
        return tuple(validate_distribution_pytree(value) for value in template)
    if isinstance(template, list):
        return [validate_distribution_pytree(value) for value in template]
    
    return template


type DistributionPyTree = Annotated[jaxtyping.PyTree, BeforeValidator(validate_distribution_pytree)]


class PyTreeSampler(SamplerCallable):

    template: DistributionPyTree = Field(default_factory=dict)
    __pydantic_extra__: dict[str, Any] = Field(init=False, default_factory=dict)

    @model_validator(mode="after")
    def _merge_distributions(self):
        validated_extra = validate_distribution_pytree(self.model_extra)
        object.__setattr__(self, "template", pytree_merge(validated_extra, self.template))
        object.__setattr__(self, "__pydantic_extra__", {})
        return self

    def __call__(self, key: jaxtyping.Key, **kwargs: dict[str, Any]) -> jaxtyping.PyTree:
        runtime_template = kwargs.pop("template", {})
        if runtime_template:
            runtime_template = validate_distribution_pytree(runtime_template)
        template = pytree_merge(runtime_template, self.template)
        if isinstance(template, Distribution):
            if kwargs:
                raise TypeError("Root-distribution PyTreeSampler does not accept runtime keyword overlays.")
            return template.sample(key)
        callable_fn = type(self).model_fields["callable"].default
        return callable_fn(self, key, **kwargs, **template)
    
    def callable(self, key: jaxtyping.Key, **template) -> jaxtyping.PyTree:
        """
        Sample an arbitrary pytree template whose leaves are ``Distribution``-like specs.

        Assumes third-party type samplers return eqx.Module, which will be treated as leaves.

        :param key: the JAX random key
        :param template: pytree whose leaves are Distribution instances or Distribution-like mappings
        :return: pytree with the same structure as ``template`` and sampled array leaves
        """
        dist_tree, other_tree = eqx.partition(template, lambda leaf: isinstance(leaf, Distribution))
        leaves, treedef = jax.tree.flatten(dist_tree, is_leaf=lambda leaf: isinstance(leaf, Distribution))
        subkeys = jax.random.split(key, len(leaves))
        samples = [dist.sample(subkey) for dist, subkey in zip(leaves, subkeys)]
        ret = eqx.combine(
            jax.tree.unflatten(treedef, samples), 
            other_tree,
            is_leaf = lambda val: eqx.is_array(val) | isinstance(val, eqx.Module)
        )
        return ret

    def sample(self, key: jaxtyping.Key):  # alias
        return self(key)


class CompressionConditioning(DictModel):
    """Configuration for selecting and populating fixed latent coordinates.

    Selector fields such as ``indices`` and artifact-specific ``blocks`` are
    retained as extra fields and forwarded to :meth:`Compression.condition_indices`.
    """

    missing: Literal["error", "nan"] = "error"
    indices: tuple[int, ...] | None = None
    blocks: tuple[int, ...] | None = None

    def selector_options(self) -> dict[str, Any]:
        """Return artifact selector options without sampler-owned policy fields."""
        return self.model_dump(exclude={"missing"}, exclude_none=True)


class CompressionNormal(DictModel):
    """Gaussian latent sampling with configurable center and covariance."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["normal"] = "normal"
    center: Literal["empirical", "solution"] = "empirical"
    covariance: Literal["auto", "full", "diagonal"] = "auto"
    covariance_scale: float = Field(default=1.0, ge=0, allow_inf_nan=False)


class CompressionUniform(DictModel):
    """Independent uniform sampling within fitted latent bounds."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["uniform"] = "uniform"


class CompressionArtifact(DictModel):
    """Sampling delegated to the compression artifact."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["artifact"] = "artifact"


class CompressionSampler(SamplerCallable):
    """Sample a compression artifact's latent space.

    :param compression: preloaded compression or HDF5 artifact path.
    :param distribution: latent distribution configuration keyed by ``kind``.
    :param template: optional shape/dtype pytree for unpacking non-reconstructed latents.
    :param reconstruct: whether to decode sampled coordinates through the compression artifact.
    :param conditioning: optional latent selector and missing-template policy.
    """

    model_config = ConfigDict(extra="forbid")

    compression: Path | str | Compression
    distribution: Annotated[
        CompressionNormal | CompressionUniform | CompressionArtifact, Field(discriminator="kind")
    ] = Field(default_factory=CompressionNormal)
    template: ShapeDtypePyTree | None = None
    reconstruct: bool = False
    conditioning: CompressionConditioning | None = None
    _resolved_compression: Compression | None = PrivateAttr(default=None)
    _condition_indices: tuple[int, ...] | None = PrivateAttr(default=None)

    def resolve_compression(self) -> Compression:
        """Load and cache the configured compression artifact outside JIT regions."""
        if self._resolved_compression is not None:
            return self._resolved_compression
        artifact = self.compression
        resolved = artifact if isinstance(artifact, Compression) else Compression.load(Path(artifact))
        object.__setattr__(self, "_resolved_compression", resolved)
        return resolved

    def resolve_sampler(self) -> "CompressionSampler":
        """Validate artifact statistics required by the configured distribution."""
        compression = self.resolve_compression()
        if isinstance(self.distribution, CompressionUniform) and compression.latent_bounds() is None:
            raise ValueError("Uniform latent sampling requires compression latent bounds.")
        if isinstance(self.distribution, CompressionNormal):
            self._normal_statistics(compression, self.distribution)
        if self.conditioning is not None:
            if isinstance(self.distribution, CompressionArtifact):
                raise ValueError("Artifact-defined latent sampling does not support conditioning.")
            indices = compression.condition_indices(**self.conditioning.selector_options())
            object.__setattr__(self, "_condition_indices", indices)
        return self

    @staticmethod
    def _unpack(vector: jaxtyping.PyTree, template: ShapeDtypePyTree | None) -> jaxtyping.PyTree:
        """Restore one flat vector into a shape/dtype template."""
        if template is None:
            return vector
        values = jnp.asarray(vector)
        leaves, treedef = jax.tree.flatten(template)
        offset = 0
        unpacked: list[Any] = []
        for leaf in leaves:
            if not is_shape_dtype(leaf):
                unpacked.append(leaf)
                continue
            size = int(np.prod(leaf.shape, dtype=int))
            unpacked.append(jnp.asarray(values[offset : offset + size], dtype=leaf.dtype).reshape(leaf.shape))
            offset += size
        if offset != values.shape[-1]:
            raise ValueError("Latent sample has an incompatible template size.")
        return jax.tree.unflatten(treedef, unpacked)

    def _encode_context(
        self,
        compression: Compression,
        *,
        inputs: jaxtyping.PyTree | None,
        solution: jaxtyping.PyTree | None,
        conditions: jaxtyping.PyTree | None,
        missing: Literal["error", "nan"],
    ) -> jax.Array:
        """Gather runtime context onto the saved template and encode it."""
        assembled: dict[str, Any] = {}
        if inputs is not None:
            assembled["inputs"] = inputs
        if solution is not None:
            assembled["outputs"] = solution
        if conditions is not None:
            if not isinstance(conditions, Mapping):
                raise TypeError("CompressionSampler conditions must be a mapping rooted at inputs/outputs.")
            invalid_roots = tuple(key for key in conditions if key not in {"inputs", "outputs"})
            if invalid_roots:
                raise ValueError(
                    "CompressionSampler conditions must be rooted at inputs/outputs; "
                    f"got roots {invalid_roots}."
                )
            assembled = pytree_merge(assembled, conditions)
        gathered = compression.gather_conditioning_sample(assembled, missing=missing)
        return jnp.asarray(compression.compress(gathered))

    @staticmethod
    def _scatter_conditioned(
        conditioned: jax.Array,
        sampled: jax.Array,
        condition_indices: tuple[int, ...],
        sample_indices: tuple[int, ...],
    ) -> jax.Array:
        """Assemble conditioned and sampled partitions in canonical latent order."""
        dtype = jnp.result_type(conditioned, sampled)
        latent = jnp.empty((len(condition_indices) + len(sample_indices),), dtype=dtype)
        latent = latent.at[jnp.asarray(condition_indices, dtype=jnp.int32)].set(conditioned)
        return latent.at[jnp.asarray(sample_indices, dtype=jnp.int32)].set(sampled)

    @staticmethod
    def _normal_statistics(
        compression: Compression, distribution: CompressionNormal
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """Select the fitted marginal moments and optional joint covariance."""
        stats = compression.latent_normal()
        if stats is None:
            raise ValueError("Normal latent sampling requires compression latent mean and standard deviation.")
        covariance = getattr(compression, "latent_covariance", None)
        if distribution.covariance == "full" and covariance is None:
            raise ValueError("Full normal latent sampling requires a saved latent covariance.")
        mean, std = stats
        joint = None if covariance is None or distribution.covariance == "diagonal" else jnp.asarray(covariance)
        return jnp.asarray(mean), jnp.asarray(std), joint

    def _draw_normal(
        self,
        key: jaxtyping.Key,
        compression: Compression,
        distribution: CompressionNormal,
        conditioned: jax.Array | None,
        condition_indices: tuple[int, ...] | None,
        sample_indices: tuple[int, ...],
        center: jax.Array | None,
    ) -> jax.Array:
        """Draw the free coordinates from fitted Gaussian moments."""
        mean, std, covariance = self._normal_statistics(compression, distribution)
        free = jnp.asarray(sample_indices, dtype=jnp.int32)
        if condition_indices is not None:
            fixed = jnp.asarray(condition_indices, dtype=jnp.int32)
            free_mean = mean[free]
            std = std[free]
            if covariance is not None:
                sigma_cc = covariance[jnp.ix_(fixed, fixed)]
                sigma_uc = covariance[jnp.ix_(free, fixed)]
                gain = sigma_uc @ jnp.linalg.pinv(sigma_cc, hermitian=True)
                if center is None:
                    assert conditioned is not None
                    free_mean = free_mean + gain @ (conditioned - mean[fixed])
                covariance = covariance[jnp.ix_(free, free)] - gain @ sigma_uc.T
                covariance = 0.5 * (covariance + covariance.T)
            mean = free_mean
        if center is not None:
            mean = center
        scale = distribution.covariance_scale
        if scale == 0:
            return mean
        if covariance is None:
            return normal(key, shape=(len(sample_indices),), mean=mean, std=std * scale**0.5)
        return jax.random.multivariate_normal(key, mean, covariance * scale, method="svd")

    def callable(
        self,
        key: jaxtyping.Key,
        inputs: jaxtyping.PyTree | None = None,
        solution: jaxtyping.PyTree | None = None,
        conditions: jaxtyping.PyTree | None = None,
        **kwargs: Any,
    ) -> jaxtyping.PyTree:
        """Draw one configured latent sample, optionally conditioned on runtime context."""
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected CompressionSampler runtime options: {names}.")
        compression = self.resolve_compression()
        if self.conditioning is not None and self._condition_indices is None:
            self.resolve_sampler()
        distribution = self.distribution
        if isinstance(distribution, CompressionArtifact):
            latent = compression.sample(key)
        else:
            condition_indices = self._condition_indices
            sample_indices = tuple(range(compression.latent_size()))
            observed = conditioned = None
            if condition_indices is not None:
                assert self.conditioning is not None
                observed = self._encode_context(
                    compression, inputs=inputs, solution=solution, conditions=conditions,
                    missing=self.conditioning.missing,
                )
                conditioned = observed[jnp.asarray(condition_indices, dtype=jnp.int32)]
                selected = set(condition_indices)
                sample_indices = tuple(index for index in sample_indices if index not in selected)

            if not sample_indices and conditioned is not None:
                # The artifact returns condition indices in canonical order.
                latent = conditioned
            else:
                free = jnp.asarray(sample_indices, dtype=jnp.int32)
                if isinstance(distribution, CompressionUniform):
                    bounds = compression.latent_bounds()
                    if bounds is None:
                        raise ValueError("Uniform latent sampling requires compression latent bounds.")
                    minval, maxval = bounds
                    if condition_indices is not None:
                        minval, maxval = jnp.asarray(minval)[free], jnp.asarray(maxval)[free]
                    latent = uniform(key, shape=(len(sample_indices),), minval=minval, maxval=maxval)
                else:
                    center = None
                    if distribution.center == "solution":
                        if solution is None:
                            raise ValueError("Solution-centered latent sampling requires a runtime solution.")
                        baseline = observed if conditions is None else None
                        if baseline is None:
                            # Overrides can supply fixed values missing from the baseline.
                            missing = "nan" if condition_indices is not None else "error"
                            baseline = self._encode_context(
                                compression, inputs=inputs, solution=solution, conditions=None, missing=missing,
                            )
                        center = baseline[free]
                        invalid = jnp.any(~jnp.isfinite(center))
                        message = "Solution-centered latent sampling requires finite encoded free coordinates."
                        if isinstance(invalid, jax.core.Tracer):
                            center = eqx.error_if(center, invalid, message)
                        elif invalid:
                            raise ValueError(message)
                    latent = self._draw_normal(
                        key, compression, distribution, conditioned, condition_indices, sample_indices, center
                    )
                if condition_indices is not None:
                    assert conditioned is not None
                    latent = self._scatter_conditioned(conditioned, latent, condition_indices, sample_indices)
        return compression.reconstruct(latent) if self.reconstruct else self._unpack(latent, self.template)

    def sample(self, key: jaxtyping.Key, **kwargs: Any) -> jaxtyping.PyTree:
        """Alias for :meth:`__call__`."""
        return self(key, **kwargs)


class SolverSampler(SamplerCallable):
    """Re-solve an implicit model after merging sampled conditions into its inputs.

    The model supplies its bound ``solve`` method at call time.  Conditions override
    matching paths in ``inputs`` and may add new paths.
    """

    def callable(
        self,
        key: jaxtyping.Key,
        inputs: jaxtyping.PyTree | None = None,
        solution: jaxtyping.PyTree | None = None,
        conditions: jaxtyping.PyTree | None = None,
        solve: Callable | None = None,
    ) -> jaxtyping.PyTree:
        """Return a solution computed with condition-overridden inputs.

        :param key: unused random key, accepted for sampler compatibility
        :param inputs: baseline model inputs
        :param solution: baseline solution used when no re-solve is requested
        :param conditions: partial input pytree overrides
        :param solve: bound model solver accepting inputs
        :return: recomputed or baseline solution
        """
        del key
        if conditions is None:
            if solution is not None:
                return solution
            if solve is None:
                raise ValueError("SolverSampler requires a solve callable when no solution is provided.")
            return solve(inputs)
        if solve is None:
            raise ValueError("SolverSampler requires a solve callable.")
        return solve(pytree_merge(inputs, conditions))


class NearSolutionSampler(PyTreeSampler):

    scale: jaxtyping.PyTree[ArrayLike | RelativeScale] = 1.0

    def _scale_noise(self, noise: jaxtyping.PyTree, solution: jaxtyping.PyTree) -> jaxtyping.PyTree:
        """Scale noise using a reference solution."""
        def _is_relative_scale_spec(value: Any) -> bool:
            """Return True when ``value`` is a ``(reducer, factor)`` relative-scale specification."""
            return isinstance(value, tuple | list) and len(value) == 2 and (
                isinstance(value[0], str | UnaryOp) or callable(value[0])
            )

        def _resolve_scale_leaf(reference: ArrayLike, scale_spec: ArrayLike | RelativeScale) -> ArrayLike:
            """Resolve one scale leaf, supporting both absolute and relative scale specifications."""
            if _is_relative_scale_spec(scale_spec):
                reducer, factor = scale_spec
                reducer_fn = UnaryOp(reducer)
                return jnp.asarray(reducer_fn(jnp.asarray(reference))) * jnp.asarray(factor)
            return jnp.asarray(scale_spec)

        def _broadcast_like(template: jaxtyping.PyTree, value: ArrayLike | jaxtyping.PyTree) -> jaxtyping.PyTree:
            """Broadcast a scalar or pytree ``value`` across the structure of ``template`` when needed."""
            if _is_relative_scale_spec(value):
                return jax.tree.map(lambda _: value, template)
            if isinstance(value, Mapping) or (isinstance(value, Sequence) and not isinstance(value, str | bytes)):
                return value
            return jax.tree.map(lambda _: value, template)
        
        scale_tree = _broadcast_like(solution, self.scale)
        resolved_scale = jax.tree.map(_resolve_scale_leaf, solution, scale_tree)
        scaled_noise = jax.tree.map(
            lambda sample, sample_scale: jnp.asarray(sample) * jnp.asarray(sample_scale),
            noise,
            resolved_scale,
        )
        return scaled_noise

    def callable(
        self, 
        key: jaxtyping.Key, 
        inputs: jaxtyping.PyTree | None = None, 
        solution: jaxtyping.PyTree | None = None,
        conditions: jaxtyping.PyTree | None = None,
        **template
    ) -> jaxtyping.PyTree:
        """
        Sample an output pytree by adding sampled noise to a reference solution pytree.

        :param key: the JAX random key
        :param inputs: optional conditioning inputs passed for API consistency
        :param solution: reference output pytree to perturb
        :param conditions: pre-sampled noise pytree; when omitted, sample from ``template``
        :param **template: contains a Pytree of Distribution-like objects for sampling noise
        :return: sampled output pytree with the same structure as ``solution``
        """
        del inputs
        if solution is None:
            raise ValueError(
                "NearSolutionSampler requires a reference solution; compute it explicitly or enable solving "
                "in the calling data-generation workflow."
            )
        
        noise = conditions
        if noise is None:
            noise = PyTreeSampler.model_fields["callable"].default(self, key, **template)
        scaled_noise = self._scale_noise(noise, solution)
        return jax.tree.map(lambda ref, delta: jnp.asarray(ref) + delta, solution, scaled_noise)
    
    def sample(
        self, 
        key: jaxtyping.Key, 
        inputs: jaxtyping.PyTree | None = None, 
        solution: jaxtyping.PyTree | None = None,
        conditions: jaxtyping.PyTree | None = None,
    ) -> jaxtyping.PyTree:
        """Just a convenience alias."""
        return self(key, inputs=inputs, solution=solution, conditions=conditions)


def gen_keys(
    indices: int | Iterable[int],
    seed: int | None = None,
    path: str | os.PathLike | None = None,
    skip: Callable[[str | os.PathLike], bool] | Literal['existing'] | None = None
) -> Generator[tuple[jaxtyping.Key, Optional[str | os.PathLike]], None, None]:
    """
    Generator of jax random keys from a given seed. Optionally generate a matching path for saving samples.

    :param indices: the number of keys to generate, or the specific indices (defaults to range(indices))
    :param seed: the jax random seed for the base key
    :param path: optional, if provided also creates and yields a path/seed_i/sample_j folder structure
    :param skip: optional, if provided along with path, this decides whether to skip a certain directory
    :yield: (key_i, Optional[path_i]), the jax random key for each index and optionally the associated path
    """
    if seed is None:
        seed = int(time.time())
    base_key = jax.random.key(seed)

    if isinstance(indices, int):
        indices = range(indices)

    if skip == 'existing':
        skip = lambda p: Path(p).exists()
    if skip is None:
        skip = lambda p: False

    if path is not None:
        seed_path = Path(path) / f"seed_{seed}"
        os.makedirs(seed_path, exist_ok=True)
        info_path = Path(path) / "romjax.txt"
        if not info_path.exists():
            with open(info_path, "w") as fd:
                fd.write(f"Date: {time.asctime()}\n\n"
                        f"This directory has been used as a `romjax` sampling location.\n"
                        f"The structure is seed_i/sample_j for the jth sample of random seed i.\n")
    
    for i in indices:
        if path is not None:
            p = seed_path / f"sample_{i}"

            if skip(p):
                continue

            os.makedirs(p, exist_ok=True)
            yield jax.random.fold_in(base_key, i), p
        
        else:
            yield jax.random.fold_in(base_key, i)
