"""Tests for nerdit.toml project configuration parsing."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from nerdit.config.app_config import validate_hooks_section
from nerdit.config.project import (
    DeclarationError,
    DeployConfig,
    describe_project_config_error,
    find_project_config,
    load_project_config,
    parse_ai_bindings,
    parse_hooks,
    parse_project_declaration,
)
from nerdit.daemon.errors import NerditError

# --- find_project_config ---


def test_find_project_config_in_cwd(tmp_path):
    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text("[run]\nscript = 'train.py'\n")
    result = find_project_config(start=tmp_path)
    assert result == toml_file


def test_find_project_config_walks_up(tmp_path):
    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text("[run]\nscript = 'train.py'\n")
    subdir = tmp_path / "src" / "models"
    subdir.mkdir(parents=True)
    result = find_project_config(start=subdir)
    assert result == toml_file


def test_find_project_config_not_found(tmp_path):
    subdir = tmp_path / "empty"
    subdir.mkdir()
    result = find_project_config(start=subdir)
    assert result is None


# --- load_project_config -----------------------------------------------------


def test_load_project_config_no_file():
    config = load_project_config(path=Path("/nonexistent/nerdit.toml"))
    assert config is None


def test_load_project_config_ignores_leftover_batch_sections(tmp_path):
    """A pre-pivot repo still carrying [run]/[data]/[scheduling] must still parse.

    WP5 dropped ``RunConfig``/``SchedulingConfig``/``ProjectConfig.data``.
    ``load_project_config`` builds the model from explicit per-section kwargs,
    so a stale table is simply never read — ``nerdit deploy`` must NOT start
    failing at parse time for repos that never cleaned their nerdit.toml.
    """
    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text(
        '[run]\nscript = "train.py"\ngpus = 2\n\n'
        '[data]\ndataset = "/data/imagenet:/data"\n\n'
        '[scheduling]\ntime_window = "22:00-06:00"\n\n'
        "[deploy]\nname = 'my-app'\nport = 8000\n"
    )

    config = load_project_config(path=toml_file)

    assert config is not None
    assert config.deploy is not None
    assert config.deploy.name == "my-app"
    assert not hasattr(config, "run")
    assert not hasattr(config, "data")
    assert not hasattr(config, "scheduling")


# --- [deploy] section (P2 / S4) ----------------------------------------------


def test_deploy_config_parsed(tmp_path):
    from nerdit.config.project import load_project_config

    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text("[deploy]\nname = 'my-app'\nport = 8000\ngpus = 0\nstart = 'npm start'\n")
    config = load_project_config(path=toml_file)
    assert config.deploy is not None
    assert config.deploy.name == "my-app"
    assert config.deploy.port == 8000
    assert config.deploy.gpus == 0
    assert config.deploy.start == "npm start"
    assert config.deploy.health is None


def test_deploy_absent_yields_none(tmp_path):
    from nerdit.config.project import load_project_config

    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text('[run]\nscript = "train.py"\n')
    config = load_project_config(path=toml_file)
    assert config.deploy is None


def test_deploy_gpus_default_zero(tmp_path):
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="svc", port=9000)
    assert cfg.gpus == 0
    assert cfg.start is None


# --- [deploy] validation (P4 / S3) --------------------------------------------


def test_deploy_config_valid():
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app-2", port=8000, gpus=1)
    assert cfg.name == "my-app-2"
    assert cfg.port == 8000
    assert cfg.gpus == 1


@pytest.mark.parametrize("bad_name", ["My_App", "-bad", "UPPER", "bad-", "", "a" * 64])
def test_deploy_config_invalid_name(bad_name):
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError, match="DNS label"):
        DeployConfig(name=bad_name, port=8000)


def test_deploy_config_volumes_valid():
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app", volumes=["data:/data", "cache:/var/cache"])
    assert cfg.volumes == ["data:/data", "cache:/var/cache"]


@pytest.mark.parametrize(
    "bad_volumes",
    [
        ["data"],  # missing ':'
        ["Bad:/data"],  # uppercase volname
        ["under_score:/data"],  # underscore volname
        ["data:relative"],  # non-absolute container path
        ["data:/"],  # forbidden root
        ["data:/workspace"],  # forbidden workspace
        ["data:/proc"],  # kernel-virtual root
        ["data:/data/../etc"],  # non-normalized
        ["data:/a", "data:/b"],  # duplicate name
        ["one:/data", "two:/data"],  # duplicate path
        [f"v{i}:/p{i}" for i in range(9)],  # >8 volumes
        ["../../etc:/x"],  # traversal never encodes in a volname
        ["x://workspace"],  # doubled leading slash — kernel collapses //x -> /x
        ["x://"],  # doubled slash collapsing to forbidden root
        ["x://proc"],  # doubled slash collapsing to a kernel-virtual root
    ],
)
def test_deploy_config_volumes_invalid(bad_volumes):
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError):
        DeployConfig(name="my-app", volumes=bad_volumes)


@pytest.mark.parametrize("bad_port", [0, 70000, -1])
def test_deploy_config_port_out_of_range(bad_port):
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError):
        DeployConfig(name="my-app", port=bad_port)


def test_deploy_config_port_in_range():
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app", port=8000)
    assert cfg.port == 8000


def test_deploy_config_gpus_negative():
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError):
        DeployConfig(name="my-app", port=8000, gpus=-1)


@pytest.mark.parametrize("good", ["512m", "2g", "1073741824", "1.5g", "512M", "2G", "512k", "10b"])
def test_deploy_config_memory_limit_valid(good):
    """P13 WP5: docker mem_limit grammar (bare bytes or b/k/m/g, case-insensitive)."""
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app", memory_limit=good)
    assert cfg.memory_limit == good


@pytest.mark.parametrize("bad", ["lots", "-1g", "512mb", "g", "", "1gb", "512 m", "512m\n"])
def test_deploy_config_memory_limit_invalid(bad):
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError, match="memory_limit"):
        DeployConfig(name="my-app", memory_limit=bad)


@pytest.mark.parametrize(
    ("text", "size"),
    [
        ("10b", 10),
        ("1073741824", 1073741824),
        ("512k", 512 * 1024),
        ("512M", 512 * 1024**2),
        ("2g", 2 * 1024**3),
        ("1.5g", 3 * 1024**3 // 2),
        ("16gb", 16 * 1024**3),
        ("512MB", 512 * 1024**2),
    ],
)
def test_parse_memory_bytes_follows_dockers_units(text, size):
    """F39: the ceiling compares limits the way docker sizes them (binary units).

    docker-py's trailing ``b`` (``16gb``) is accepted, or a ``[containers]``
    value that booted before the check was added would stop the daemon booting.
    """
    from nerdit.config.project import parse_memory_bytes

    assert parse_memory_bytes(text) == size


@pytest.mark.parametrize("bad", ["lots", "2 gigs", "gb", "512m\n", ""])
def test_parse_memory_bytes_refuses_other_grammar(bad):
    from nerdit.config.project import parse_memory_bytes

    with pytest.raises(ValueError, match="byte count"):
        parse_memory_bytes(bad)


def test_deploy_config_memory_limit_optional():
    from nerdit.config.project import DeployConfig

    assert DeployConfig(name="my-app").memory_limit is None


@pytest.mark.parametrize("good", [0.5, 1, 1.5, 2.0, 8])
def test_deploy_config_cpu_limit_valid(good):
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app", cpu_limit=good)
    assert cfg.cpu_limit == good


@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_deploy_config_cpu_limit_invalid(bad):
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError):
        DeployConfig(name="my-app", cpu_limit=bad)


def test_deploy_config_cpu_limit_optional():
    from nerdit.config.project import DeployConfig

    assert DeployConfig(name="my-app").cpu_limit is None


def test_deploy_config_gpus_zero_accepted():
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app", port=8000, gpus=0)
    assert cfg.gpus == 0


def test_deploy_config_port_optional():
    """port may be omitted (the buildpack picks a default); still name-validated."""
    from nerdit.config.project import DeployConfig

    cfg = DeployConfig(name="my-app")
    assert cfg.port is None
    assert cfg.gpus == 0


def test_deploy_config_port_bounds_enforced_when_set():
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError):
        DeployConfig(name="my-app", port=70000)


def test_load_project_config_deploy_without_port(tmp_path):
    from nerdit.config.project import load_project_config

    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text("[deploy]\nname = 'my-app'\nstart = 'npm start'\n")
    config = load_project_config(path=toml_file)
    assert config.deploy is not None
    assert config.deploy.port is None
    assert config.deploy.start == "npm start"


def test_load_project_config_deploy_invalid_name(tmp_path):
    from pydantic import ValidationError

    from nerdit.config.project import load_project_config

    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text("[deploy]\nname = 'My_App'\nport = 8000\n")
    with pytest.raises(ValidationError, match="DNS label"):
        load_project_config(path=toml_file)


# --- P20: [deploy].release ----------------------------------------------------
#
# ``release`` is the most VALIDATED deploy command (``start`` only gets the
# credential check below): it GATES a deploy — a nonzero exit reverts the
# image — and it is shell-wrapped as ``/bin/sh -c``, so an embedded newline
# would hide a second statement from anyone reviewing the TOML.


def test_deploy_config_release_valid():
    from nerdit.config.project import DeployConfig

    cmd = "python manage.py migrate && npm run seed"
    assert DeployConfig(name="my-app", release=cmd).release == cmd


def test_deploy_config_release_optional():
    from nerdit.config.project import DeployConfig

    assert DeployConfig(name="my-app").release is None


@pytest.mark.parametrize(
    "bad",
    ["", " ", "\t", "   \t  "],
    ids=["empty", "space", "tab-only", "whitespace"],
)
def test_deploy_config_release_rejects_blank(bad):
    """Drop the key entirely to run no release step; a blank string would
    otherwise arm the crash marker for a command that does nothing."""
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError, match="non-empty command"):
        DeployConfig(name="my-app", release=bad)


@pytest.mark.parametrize(
    "bad",
    [
        "migrate\nrm -rf /",  # LF: a hidden second statement
        "migrate\r\nrm -rf /",  # CRLF
        "migrate\ttrailing",  # TAB
        "migrate\x00hidden",  # NUL
        "migrate\x7f",  # DEL
        "migrate\x1b[2Kforged",  # ESC — terminal escape / log forging
        "migrate\x85next-line",  # C1 NEL
    ],
    ids=["lf", "crlf", "tab", "nul", "del", "esc", "c1-nel"],
)
def test_deploy_config_release_rejects_control_characters(bad):
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    with pytest.raises(ValidationError, match="control characters"):
        DeployConfig(name="my-app", release=bad)


def test_deploy_config_release_validator_message_never_echoes_the_value():
    """Security: the control characters are exactly what makes the value unsafe
    to interpolate into a message that then rides the 422 envelope, ``job_logs``,
    ``/diagnose`` and the archive-first audit trail.

    Asserted on ``errors()[0]["msg"]`` because that — not ``str(exc)`` — is what
    both 422 builders interpolate (``validate_deploy_fields`` in
    ``config/app_config.py`` and ``_parse_deploy_defaults`` in
    ``daemon/deploy_pipeline.py``). Pydantic's own ``str(ValidationError)``
    repr does carry an ``input=`` echo; it must never reach a response, which
    the route-tier twin in ``tests/test_routes_app_config.py`` pins end to end.
    """
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    payload = "migrate\x1b[2K\x00FORGED-AUDIT-LINE"
    with pytest.raises(ValidationError) as exc:
        DeployConfig(name="my-app", release=payload)
    msg = exc.value.errors()[0]["msg"]
    assert "FORGED-AUDIT-LINE" not in msg
    assert "\x00" not in msg and "\x1b" not in msg
    assert "control characters" in msg


def test_deploy_config_release_max_length():
    from pydantic import ValidationError

    from nerdit.config.project import DeployConfig

    assert DeployConfig(name="my-app", release="x" * 4096).release == "x" * 4096
    with pytest.raises(ValidationError):
        DeployConfig(name="my-app", release="x" * 4097)


def test_load_project_config_parses_release(tmp_path):
    from nerdit.config.project import load_project_config

    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text(
        "[deploy]\nname = 'my-app'\nrelease = 'alembic upgrade head && echo done'\n"
    )
    config = load_project_config(path=toml_file)
    assert config.deploy.release == "alembic upgrade head && echo done"


def test_load_project_config_rejects_multiline_release(tmp_path):
    """A TOML triple-quoted string is the natural way to write a multi-line
    migration; it must be refused at parse time, not silently shell-wrapped."""
    from pydantic import ValidationError

    from nerdit.config.project import load_project_config

    toml_file = tmp_path / "nerdit.toml"
    toml_file.write_text('[deploy]\nname = "my-app"\nrelease = """\nmigrate\nseed\n"""\n')
    with pytest.raises(ValidationError, match="control characters"):
        load_project_config(path=toml_file)


# --- F56: credential literals in [deploy] start/release and [ai].base_url -------


@pytest.mark.parametrize("field", ["start", "release"])
@pytest.mark.parametrize(
    "command",
    ["psql postgresql://app:hunter2-sentinel@db/app", "./worker --token=hunter2-sentinel"],
)
def test_deploy_command_with_credential_is_rejected_without_echo(field, command):
    with pytest.raises(ValidationError) as exc:
        DeployConfig(name="my-app", **{field: command})
    assert exc.value.errors()[0]["msg"].startswith(
        f"Value error, Invalid [deploy] {field}: it looks like it embeds a credential"
    )
    assert "hunter2-sentinel" not in str(exc.value)


@pytest.mark.parametrize("field", ["start", "release"])
def test_plain_deploy_command_still_passes(field):
    assert getattr(DeployConfig(name="my-app", **{field: "uvicorn app:app"}), field) == (
        "uvicorn app:app"
    )


def test_long_start_is_checked_in_linear_time():
    # An unbounded scheme in the `scheme://user@` alternative made this ~7 s.
    began = time.perf_counter()
    DeployConfig(name="my-app", start="uvicorn " + "a" * 32_768)
    assert time.perf_counter() - began < 1.0


def _api_binding(base_url: str) -> dict:
    return {"provider": "api", "model": "m", "base_url": base_url, "api_key": "${secrets.KEY}"}


@pytest.mark.parametrize(
    "base_url",
    [
        "https://svc:hunter2-sentinel@api.example.com/v1",
        "https://hunter2-sentinel@api.example.com/v1",
        "https://api.example.com/v1?key=hunter2-sentinel",
    ],
)
def test_ai_base_url_with_credential_is_rejected_without_echo(base_url):
    with pytest.raises(ValueError) as exc:
        parse_ai_bindings({"default": _api_binding(base_url)})
    assert "hunter2-sentinel" not in str(exc.value)
    assert "'https://api.example.com'" in str(exc.value)


def test_ai_base_url_without_credential_still_passes():
    bindings = parse_ai_bindings({"default": _api_binding("https://api.example.com/v1")})
    assert bindings["default"].base_url == "https://api.example.com/v1"


def test_load_project_config_rejects_non_table_deploy(tmp_path):
    """A scalar/array [deploy] is a config error, not a TypeError from ``**``."""
    path = tmp_path / "nerdit.toml"
    path.write_text('deploy = "never-print-this"\n')
    with pytest.raises(ValueError, match=r"\[deploy\] in nerdit.toml must be a table"):
        load_project_config(path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "never-print-this=x"},
        {"name": "a", "memory_limit": "never-print-this"},
        {"name": "a", "volumes": ["never-print-this"]},
        {"name": "a", "volumes": ["ok:/never-print-this/../x"]},
        {"name": "a", "volumes": ["v:/a", "v:/never-print-this"]},
    ],
)
def test_deploy_validator_messages_are_value_free(kwargs):
    """These messages reach 422 bodies, CLI output and agent transcripts."""
    with pytest.raises(ValidationError) as excinfo:
        DeployConfig(**kwargs)
    assert "never-print-this" not in describe_project_config_error(excinfo.value)


# --- [hooks.<name>] (inbound webhooks) ---


def test_hooks_section_parses_the_five_keys():
    hooks = parse_hooks(
        {
            "stripe": {"sender": "stripe", "path": "/webhooks/stripe"},
            "shop-x": {
                "sender": "hmac",
                "path": "/w",
                "header": "X-Signature-256",
                "prefix": "sha256=",
                "secret": "${vars.SHOP_SECRET}",
            },
            "open": {"sender": "none", "path": "/"},
        }
    )
    assert hooks["stripe"].secret is None
    shop = hooks["shop-x"]
    assert (shop.header, shop.prefix, shop.secret) == (
        "X-Signature-256",
        "sha256=",
        "${secrets.SHOP_SECRET}",  # the ${vars.} alias is stored in its secrets form
    )


def test_hooks_refuse_a_literal_secret_value_without_echoing_it():
    with pytest.raises(ValidationError) as exc:
        parse_hooks({"stripe": {"sender": "stripe", "path": "/", "secret": "whsec_LEAK123"}})
    assert "whsec_LEAK123" not in str(exc.value)
    with pytest.raises(NerditError) as wrapped:
        validate_hooks_section(
            {"stripe": {"sender": "stripe", "path": "/", "secret": "whsec_LEAK123"}}
        )
    assert wrapped.value.code == "deploy.invalid_hooks"
    assert "whsec_LEAK123" not in str(wrapped.value.message)


@pytest.mark.parametrize(
    "table",
    [
        {"sender": "hmac", "path": "/"},  # hmac without header
        {"sender": "stripe", "path": "/", "header": "X-Sig"},  # header without hmac
        {"sender": "github", "path": "/", "prefix": "sha256="},  # prefix without hmac
        {"sender": "none", "path": "/", "secret": "${secrets.X}"},  # none with secret
        {"sender": "paypal", "path": "/"},
        {"sender": "stripe", "path": "no-slash"},
        {"sender": "stripe", "path": "/a?b=1"},
        {"sender": "stripe", "path": "/a#frag"},
        {"sender": "stripe", "path": "/a b"},
        {"sender": "stripe", "path": "/" + "a" * 512},
        {"sender": "hmac", "path": "/", "header": "X-Sig", "prefix": "p" * 33},
        {"sender": "stripe", "path": "/", "extra": 1},
    ],
)
def test_hmac_requires_header_and_none_forbids_secret(table):
    with pytest.raises(ValidationError):
        parse_hooks({"h": table})


@pytest.mark.parametrize(
    "header",
    [
        "Authorization",
        "cookie",
        "HOST",
        "Forwarded",
        "X-Forwarded-For",
        "x-nerdit-hook",
        "X Sig",
        "",
    ],
)
def test_hook_header_refuses_authorization_cookie_host_forwarded_and_stripped_prefixes(header):
    with pytest.raises(ValidationError) as exc:
        parse_hooks({"h": {"sender": "hmac", "path": "/", "header": header}})
    assert "input_value" not in str(exc.value)  # hide_input_in_errors


@pytest.mark.parametrize("name", ["a", "stripe", "shop-2", "a" * 32])
def test_hook_names_follow_the_lowercase_hyphen_grammar(name):
    assert name in parse_hooks({name: {"sender": "none", "path": "/"}})


@pytest.mark.parametrize("name", ["", "Stripe", "2x", "a_b", "a-", "-a", "a" * 33, "é"])
def test_hook_names_refuse_everything_else_without_echoing(name):
    with pytest.raises(ValueError) as exc:
        parse_hooks({name: {"sender": "none", "path": "/"}})
    assert "NERDIT_HOOK_<NAME>" in str(exc.value)


def test_a_project_declaration_refuses_a_root_hooks_table():
    data = {
        "project": {"name": "shop"},
        "services": {"web": {"port": 8000}},
        "hooks": {"stripe": {"sender": "stripe", "path": "/"}},
    }
    with pytest.raises(DeclarationError, match=r"\[hooks\] is for a single-app"):
        parse_project_declaration(data)
