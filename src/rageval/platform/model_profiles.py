"""Configurable model profiles, provider presets, overrides, and early validation."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from rageval.platform.errors import NotFoundError, ValidationError
from rageval.platform.models import ModelsConfig, ModelSpec, utc_now
from rageval.platform.projects import ProjectRegistry
from rageval.platform.registry import atomic_write, default_root

ModelRole = Literal["embedding", "reranker", "llm", "judge"]

_PROFILE_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]{1,63}$"

VALID_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "provider": "openai-compatible",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    },
    "openrouter": {
        "provider": "openai-compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "provider": "openai-compatible",
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "",
    },
    "cohere": {
        "provider": "cohere",
        "base_url": "https://api.cohere.com",
        "api_key_env": "COHERE_API_KEY",
    },
    "claude-cli": {
        "provider": "claude-cli",
        "base_url": "",
        "api_key_env": "",
    },
    "local-hashing": {
        "provider": "hashing",
        "base_url": "",
        "api_key_env": "",
    },
    "local-extractive": {
        "provider": "extractive",
        "base_url": "",
        "api_key_env": "",
    },
    "local-lexical": {
        "provider": "lexical",
        "base_url": "",
        "api_key_env": "",
    },
    "sentence-transformers": {
        "provider": "sentence-transformers",
        "base_url": "",
        "api_key_env": "",
    },
}

_PARAM_SHORTHAND_KEYS: tuple[str, ...] = (
    "dimensions",
    "dimension",
    "effort",
    "reasoning_effort",
    "temperature",
)

_SPEC_FIELDS: tuple[str, ...] = (
    "provider",
    "model",
    "base_url",
    "api_key_env",
    "family",
    "parameters",
    "prompt_template",
    "max_tokens",
    "retries",
    "input_price_per_1k",
    "output_price_per_1k",
)

_EMBEDDING_PROVIDERS = frozenset({"hashing", "sentence-transformers", "openai-compatible"})
_RERANKER_PROVIDERS = frozenset({"none", "lexical", "cohere", "cross_encoder", "http"})
_LLM_PROVIDERS = frozenset({"extractive", "openai-compatible", "claude-cli"})


def apply_preset(data: dict[str, Any]) -> dict[str, Any]:
    """Expand a ``preset`` key into provider/base_url/api_key_env defaults."""
    copied = dict(data)
    preset_name = copied.pop("preset", None)
    if not preset_name:
        return copied
    if not isinstance(preset_name, str) or preset_name not in PROVIDER_PRESETS:
        known = ", ".join(sorted(PROVIDER_PRESETS))
        raise ValidationError(
            f"unknown provider preset '{preset_name}'",
            f"use one of: {known}",
        )
    preset = PROVIDER_PRESETS[preset_name]
    for field in ("provider", "base_url", "api_key_env"):
        if field not in copied:
            copied[field] = preset[field]
    return copied


def normalize_spec_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Apply presets and promote shorthand parameter keys into ``parameters``."""
    data = apply_preset(raw)
    raw_params = data.get("parameters")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = dict(raw_params)
    else:
        raise ValidationError("model 'parameters' must be an object")

    for key in _PARAM_SHORTHAND_KEYS:
        if key in data:
            value = data.pop(key)
            if key not in params:
                params[key] = value
    data["parameters"] = params
    return data


def merge_spec_overrides(base: ModelSpec, overrides: dict[str, Any]) -> ModelSpec:
    """Apply lightweight overrides onto a base ``ModelSpec`` without mutating it."""
    cleaned = apply_preset(overrides)
    base_dict = base.model_dump()
    base_params = dict(base_dict.get("parameters") or {})

    raw_override_params = cleaned.get("parameters")
    if raw_override_params is None:
        override_params: dict[str, Any] = {}
    elif isinstance(raw_override_params, dict):
        override_params = dict(raw_override_params)
    else:
        raise ValidationError("model 'parameters' override must be an object")

    for key in _PARAM_SHORTHAND_KEYS:
        if key in cleaned:
            override_params[key] = cleaned[key]

    # Clear conflicting alias keys so an override cleanly replaces the base value.
    if "dimensions" in override_params:
        base_params.pop("dimension", None)
    if "dimension" in override_params:
        base_params.pop("dimensions", None)
    if "reasoning_effort" in override_params:
        base_params.pop("effort", None)
    if "effort" in override_params:
        base_params.pop("reasoning_effort", None)

    base_params.update(override_params)

    for field in _SPEC_FIELDS:
        if field == "parameters":
            continue
        if field in cleaned:
            base_dict[field] = cleaned[field]
    base_dict["parameters"] = base_params
    try:
        return ModelSpec.model_validate(base_dict)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


class ModelProfile(BaseModel):
    """A named, role-typed model profile stored in the catalog."""

    id: str = Field(pattern=_PROFILE_ID_PATTERN)
    role: ModelRole
    spec: ModelSpec
    description: str = ""
    registered_at: str = Field(default_factory=utc_now)

    @model_validator(mode="before")
    @classmethod
    def coerce_flat_spec(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if "spec" in value and isinstance(value["spec"], dict):
            data = dict(value)
            data["spec"] = normalize_spec_dict(data["spec"])
            return data
        data = dict(value)
        spec_raw: dict[str, Any] = {}
        for key in (*_SPEC_FIELDS, *_PARAM_SHORTHAND_KEYS, "preset"):
            if key in data:
                spec_raw[key] = data.pop(key)
        if spec_raw:
            data["spec"] = normalize_spec_dict(spec_raw)
        return data

    @property
    def fingerprint(self) -> str:
        return self.spec.fingerprint


def _validate_dimensions(spec: ModelSpec, role: ModelRole) -> None:
    params = spec.parameters
    has_dims = "dimensions" in params
    has_dim = "dimension" in params
    if not (has_dims or has_dim):
        return
    if role != "embedding":
        raise ValidationError(
            f"'dimensions' is only valid for embedding models, not '{role}'"
        )
    if has_dims and has_dim and params["dimensions"] != params["dimension"]:
        raise ValidationError("conflicting 'dimensions' and 'dimension' values in parameters")
    dim = params["dimensions"] if has_dims else params["dimension"]
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValidationError("embedding dimensions must be a positive integer")
    if spec.provider == "hashing" and dim < 8:
        raise ValidationError("hashing embedding dimensions must be >= 8")


def _validate_effort(spec: ModelSpec, role: ModelRole) -> None:
    params = spec.parameters
    has_effort = "effort" in params
    has_reasoning = "reasoning_effort" in params
    if not (has_effort or has_reasoning):
        return
    if role not in {"llm", "judge"}:
        raise ValidationError(
            f"'effort' / 'reasoning_effort' is only valid for llm/judge models, not '{role}'"
        )
    if has_effort and has_reasoning and params["effort"] != params["reasoning_effort"]:
        raise ValidationError("conflicting 'effort' and 'reasoning_effort' values in parameters")
    effort = params["reasoning_effort"] if has_reasoning else params["effort"]
    if not isinstance(effort, str) or effort not in VALID_EFFORTS:
        allowed = ", ".join(sorted(VALID_EFFORTS))
        raise ValidationError(
            f"invalid reasoning effort '{effort}'",
            f"use one of: {allowed}",
        )


def _validate_temperature(spec: ModelSpec, role: ModelRole) -> None:
    if "temperature" not in spec.parameters:
        return
    temp = spec.parameters["temperature"]
    if temp is None:
        return
    if isinstance(temp, bool) or not isinstance(temp, (int, float)):
        raise ValidationError("temperature must be a number or null")
    if float(temp) < 0.0 or float(temp) > 2.0:
        raise ValidationError("temperature must be between 0.0 and 2.0")
    if role == "judge" and float(temp) != 0.0:
        raise ValidationError("judge temperature must be 0 or null")


def validate_model_spec(
    spec: ModelSpec,
    *,
    role: ModelRole,
    check_env: bool = True,
    strict_provider: bool = True,
) -> None:
    """Validate provider, dimensions, effort, temperature, prompt, and env credentials."""
    if strict_provider:
        if role == "embedding":
            if spec.provider not in _EMBEDDING_PROVIDERS:
                raise ValidationError(
                    f"unsupported embedding provider '{spec.provider}'",
                    f"use one of: {', '.join(sorted(_EMBEDDING_PROVIDERS))}",
                )
            if spec.provider == "openai-compatible" and not spec.base_url:
                raise ValidationError("openai-compatible embedding requires base_url")
        elif role == "reranker":
            if spec.provider not in _RERANKER_PROVIDERS:
                raise ValidationError(
                    f"unsupported reranker provider '{spec.provider}'",
                    f"use one of: {', '.join(sorted(_RERANKER_PROVIDERS))}",
                )
            if spec.provider == "http" and not spec.base_url:
                raise ValidationError("http reranker requires base_url")
        elif role == "llm":
            if spec.provider not in _LLM_PROVIDERS:
                raise ValidationError(
                    f"unsupported llm provider '{spec.provider}'",
                    f"use one of: {', '.join(sorted(_LLM_PROVIDERS))}",
                )
            if spec.provider == "openai-compatible" and not spec.base_url:
                raise ValidationError("openai-compatible llm requires base_url")
            if spec.provider == "claude-cli" and spec.api_key_env:
                raise ValidationError("claude-cli llm uses the subscription, not an API key")
        elif role == "judge":
            try:
                ModelsConfig._validate_judge_spec(spec)
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc

    if role == "llm" and spec.prompt_template and (
        "{{QUESTION}}" not in spec.prompt_template
        or "{{EVIDENCE}}" not in spec.prompt_template
    ):
        raise ValidationError("LLM prompt_template must include {{QUESTION}} and {{EVIDENCE}}")

    _validate_dimensions(spec, role)
    _validate_effort(spec, role)
    _validate_temperature(spec, role)

    if check_env and spec.api_key_env and not os.environ.get(spec.api_key_env):
        raise ValidationError(
            f"environment variable '{spec.api_key_env}' is not set",
            f"export {spec.api_key_env} before running",
        )


def validate_models_config(
    models: ModelsConfig,
    *,
    check_env: bool = True,
    strict_provider: bool = True,
) -> None:
    """Validate all model specs inside a ``ModelsConfig``."""
    validate_model_spec(
        models.llm, role="llm", check_env=check_env, strict_provider=strict_provider
    )
    validate_model_spec(
        models.embedding,
        role="embedding",
        check_env=check_env,
        strict_provider=strict_provider,
    )
    validate_model_spec(
        models.reranker,
        role="reranker",
        check_env=check_env,
        strict_provider=strict_provider,
    )
    for judge_spec in models.effective_judges:
        validate_model_spec(
            judge_spec, role="judge", check_env=check_env, strict_provider=True
        )


def _parse_catalog_payload(raw_data: Any, source: Path) -> list[dict[str, Any]]:
    if raw_data is None:
        return []
    if isinstance(raw_data, list):
        entries = raw_data
    elif isinstance(raw_data, dict):
        if "models" in raw_data:
            models_node = raw_data["models"]
            if isinstance(models_node, list):
                entries = models_node
            elif isinstance(models_node, dict):
                entries = []
                for key, item in models_node.items():
                    if not isinstance(item, dict):
                        raise ValidationError(
                            f"invalid model entry '{key}' in {source}: expected object"
                        )
                    entry = dict(item)
                    entry.setdefault("id", str(key))
                    entries.append(entry)
            else:
                raise ValidationError(f"invalid 'models' section in {source}")
        elif "id" in raw_data:
            entries = [raw_data]
        else:
            raise ValidationError(
                f"model catalog {source} must contain 'models' or a profile 'id'"
            )
    else:
        raise ValidationError(f"model catalog {source} must be a YAML/JSON object or list")

    validated: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValidationError(f"each model entry in {source} must be an object")
        validated.append(dict(item))
    return validated


def _read_structured_file(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(raw)
    return yaml.safe_load(raw)


class ModelRegistry:
    """Stores named model profiles globally and per-project."""

    def __init__(
        self,
        root: Path | None = None,
        projects: ProjectRegistry | None = None,
    ) -> None:
        self.root = root or default_root()
        self.models_dir = self.root / "models"
        self.projects = projects or ProjectRegistry(self.root)

    def _validate_profile_id(self, profile_id: str) -> None:
        if not re.fullmatch(_PROFILE_ID_PATTERN, profile_id):
            raise ValidationError(
                "profile id must contain 2 to 64 lowercase letters, digits, ., _ or -"
            )

    def _resolve_entry(
        self,
        raw_entry: dict[str, Any],
        known: dict[str, ModelProfile],
        *,
        project_id: str = "",
    ) -> ModelProfile:
        entry = dict(raw_entry)
        extends_id = entry.pop("extends", None)
        if extends_id:
            if not isinstance(extends_id, str):
                raise ValidationError("'extends' must be a profile id string")
            base = known.get(extends_id)
            if base is None:
                base = self.get(extends_id, project_id=project_id)
            role = entry.get("role") or base.role
            if role != base.role:
                raise ValidationError(
                    f"profile '{entry.get('id', '')}' role '{role}' does not match "
                    f"base profile '{extends_id}' role '{base.role}'"
                )
            override_source = (
                dict(entry["spec"]) if isinstance(entry.get("spec"), dict) else {}
            )
            for key in (*_SPEC_FIELDS, *_PARAM_SHORTHAND_KEYS, "preset"):
                if key in entry and key not in override_source:
                    override_source[key] = entry[key]
            spec = merge_spec_overrides(base.spec, override_source)
            return ModelProfile(
                id=str(entry["id"]),
                role=role,
                spec=spec,
                description=str(entry.get("description", "")),
                registered_at=str(entry.get("registered_at") or utc_now()),
            )
        try:
            return ModelProfile.model_validate(entry)
        except ValueError as exc:
            raise ValidationError(f"invalid model profile: {exc}") from exc

    def _load_file_into(
        self,
        path: Path,
        target: dict[str, ModelProfile],
        *,
        project_id: str = "",
    ) -> None:
        if not path.is_file():
            return
        try:
            payload = _read_structured_file(path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ValidationError(f"cannot read model catalog {path}: {exc}") from exc
        for entry in _parse_catalog_payload(payload, path):
            profile = self._resolve_entry(entry, target, project_id=project_id)
            target[profile.id] = profile

    def _load_global(self) -> dict[str, ModelProfile]:
        profiles: dict[str, ModelProfile] = {}
        if not self.models_dir.exists():
            return profiles
        priority = ("models.yaml", "models.yml", "models.json")
        for name in priority:
            self._load_file_into(self.models_dir / name, profiles)
        for path in sorted(self.models_dir.iterdir()):
            if not path.is_file() or path.name in priority:
                continue
            if path.suffix.lower() not in {".yaml", ".yml", ".json"}:
                continue
            self._load_file_into(path, profiles)
        return profiles

    def _load_project(
        self,
        project_id: str,
        base: dict[str, ModelProfile],
    ) -> dict[str, ModelProfile]:
        profiles = dict(base)
        project_dir = self.projects.project_dir(project_id)
        if not (project_dir / "project.yaml").is_file():
            raise NotFoundError(
                f"unknown project '{project_id}'", "call 'ival projects list'"
            )
        for name in ("models.yaml", "models.yml", "models.json"):
            self._load_file_into(project_dir / name, profiles, project_id=project_id)
        return profiles

    def _load_all(self, project_id: str = "") -> dict[str, ModelProfile]:
        profiles = self._load_global()
        if project_id:
            profiles = self._load_project(project_id, profiles)
        return profiles

    def _project_catalog_path(self, project_id: str) -> Path:
        project_dir = self.projects.project_dir(project_id)
        if not (project_dir / "project.yaml").is_file():
            raise NotFoundError(
                f"unknown project '{project_id}'", "call 'ival projects list'"
            )
        return project_dir / "models.yaml"

    def register(
        self,
        profile: ModelProfile | dict[str, Any],
        *,
        project_id: str = "",
        overwrite: bool = False,
        check_env: bool = True,
    ) -> ModelProfile:
        if isinstance(profile, ModelProfile):
            resolved = profile
        elif isinstance(profile, dict):
            existing_all = self._load_all(project_id=project_id)
            resolved = self._resolve_entry(profile, existing_all, project_id=project_id)
        else:
            raise ValidationError("model profile must be a ModelProfile or object")

        self._validate_profile_id(resolved.id)
        validate_model_spec(resolved.spec, role=resolved.role, check_env=check_env)

        if project_id:
            catalog_path = self._project_catalog_path(project_id)
            local_profiles: dict[str, ModelProfile] = {}
            self._load_file_into(catalog_path, local_profiles, project_id=project_id)
            if resolved.id in local_profiles and not overwrite:
                raise ValidationError(
                    f"model profile '{resolved.id}' already exists in project '{project_id}'",
                    "pass --overwrite to replace it",
                )
            local_profiles[resolved.id] = resolved
            payload = {
                "models": [
                    item.model_dump(mode="json")
                    for item in sorted(local_profiles.values(), key=lambda p: p.id)
                ]
            }
            atomic_write(
                catalog_path,
                yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            )
            return resolved

        if resolved.id == "models":
            raise ValidationError(
                "model profile id 'models' is reserved for the catalog file",
                "choose a different profile id",
            )
        root = self.models_dir.resolve()
        target_path = (self.models_dir / f"{resolved.id}.yaml").resolve()
        if not target_path.is_relative_to(root):
            raise ValidationError(
                f"invalid model profile path for '{resolved.id}'",
                "profile id must resolve inside the models directory",
            )
        global_profiles = self._load_global()
        if resolved.id in global_profiles and not overwrite:
            raise ValidationError(
                f"model profile '{resolved.id}' already exists",
                "pass --overwrite to replace it",
            )
        atomic_write(
            target_path,
            yaml.safe_dump(resolved.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        )
        return resolved

    def register_file(
        self,
        path: str | Path,
        *,
        project_id: str = "",
        overwrite: bool = False,
        check_env: bool = True,
    ) -> list[ModelProfile]:
        source = Path(path).expanduser()
        if not source.is_file():
            raise NotFoundError(f"model catalog file not found: {source}")
        try:
            payload = _read_structured_file(source)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ValidationError(f"cannot read model catalog {source}: {exc}") from exc
        entries = _parse_catalog_payload(payload, source)
        registered: list[ModelProfile] = []
        for entry in entries:
            registered.append(
                self.register(
                    entry,
                    project_id=project_id,
                    overwrite=overwrite,
                    check_env=check_env,
                )
            )
        return registered

    def get(self, profile_id: str, *, project_id: str = "") -> ModelProfile:
        self._validate_profile_id(profile_id)
        profiles = self._load_all(project_id=project_id)
        if profile_id not in profiles:
            raise NotFoundError(
                f"unknown model profile '{profile_id}'",
                "call 'ival models list' to see registered profiles",
            )
        return profiles[profile_id]

    def list(
        self,
        *,
        role: ModelRole | None = None,
        project_id: str = "",
    ) -> list[ModelProfile]:
        profiles = self._load_all(project_id=project_id)
        items = sorted(profiles.values(), key=lambda p: p.id)
        if role is not None:
            items = [item for item in items if item.role == role]
        return items


def resolve_model_ref(
    ref: str | dict[str, Any] | ModelSpec,
    *,
    role: ModelRole,
    registry: ModelRegistry,
    project_id: str = "",
) -> ModelSpec:
    """Resolve a profile alias, profile+override dict, or inline spec into ``ModelSpec``."""
    if isinstance(ref, ModelSpec):
        return ref
    if isinstance(ref, str):
        profile = registry.get(ref, project_id=project_id)
        if profile.role != role:
            raise ValidationError(
                f"model profile '{ref}' has role '{profile.role}', expected '{role}'"
            )
        return profile.spec.model_copy(deep=True)
    if isinstance(ref, dict):
        if "profile" in ref and "extends" in ref:
            raise ValidationError("specify either 'profile' or 'extends', not both")
        base_id = ref.get("profile") or ref.get("extends")
        if base_id is not None:
            if not isinstance(base_id, str) or not base_id:
                raise ValidationError("profile reference must be a non-empty string")
            profile = registry.get(base_id, project_id=project_id)
            if profile.role != role:
                raise ValidationError(
                    f"model profile '{base_id}' has role '{profile.role}', expected '{role}'"
                )
            overrides = {
                key: val for key, val in ref.items() if key not in {"profile", "extends"}
            }
            return merge_spec_overrides(profile.spec, overrides)
        try:
            return ModelSpec.model_validate(normalize_spec_dict(ref))
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
    raise ValidationError(f"invalid {role} model reference")


def resolve_models_config(
    raw: dict[str, Any] | ModelsConfig,
    registry: ModelRegistry,
    *,
    project_id: str = "",
) -> ModelsConfig:
    """Resolve all model role references in a ``ModelsConfig`` payload."""
    if isinstance(raw, ModelsConfig):
        return raw
    if not isinstance(raw, dict):
        raise ValidationError("models configuration must be an object")
    resolved = dict(raw)
    for role_key in ("llm", "embedding", "reranker", "judge"):
        if role_key in resolved and resolved[role_key] is not None:
            resolved[role_key] = resolve_model_ref(
                resolved[role_key],
                role=role_key,
                registry=registry,
                project_id=project_id,
            )
    if "judges" in resolved and resolved["judges"] is not None:
        raw_judges = resolved["judges"]
        if not isinstance(raw_judges, list):
            raise ValidationError("models.judges must be a list")
        resolved["judges"] = [
            resolve_model_ref(
                item,
                role="judge",
                registry=registry,
                project_id=project_id,
            )
            for item in raw_judges
        ]
    try:
        return ModelsConfig.model_validate(resolved)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
