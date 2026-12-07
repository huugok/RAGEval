"""Zero-dependency terminal UI and formatted snapshot printer for Ival."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from rageval.platform.errors import NotFoundError, ValidationError
from rageval.platform.service import IvalPlatform

try:
    import curses as _curses
except ImportError:  # pragma: no cover - Windows / minimal builds without curses
    _curses = None  # type: ignore[assignment]

curses: Any = _curses

if TYPE_CHECKING:
    from _curses import window as CursesWindow
else:
    CursesWindow = Any

TuiView = Literal[
    "overview",
    "experiments",
    "leaderboard",
    "models",
    "systems",
    "projects",
    "detail",
    "compare",
]

TAB_VIEWS: tuple[tuple[str, TuiView], ...] = (
    ("1:Overview", "overview"),
    ("2:Experiments", "experiments"),
    ("3:Leaderboard", "leaderboard"),
    ("4:Models", "models"),
    ("5:Systems", "systems"),
    ("6:Projects", "projects"),
)

_EXPERIMENT_HEADERS: tuple[str, ...] = (
    "ID",
    "System",
    "Dataset",
    "Status",
    "Recall@k",
    "nDCG@k",
    "Faithful",
    "p95 ms",
    "Cost $",
)


def _truncate(text: str, width: int) -> str:
    if width <= 1:
        return text[:width]
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def format_metric(value: Any, fmt: str = ".4f") -> str:
    """Format a numeric metric safely or return '-' when unavailable."""
    if value is None or isinstance(value, bool):
        return "-"
    if isinstance(value, (int, float)):
        return format(float(value), fmt)
    return str(value)


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align: set[int] | None = None,
    max_col_width: int = 36,
) -> list[str]:
    """Render an ASCII/Unicode table into lines of text."""
    if not rows:
        return ["(no entries)"]
    right = right_align or set()
    widths = [min(max_col_width, len(str(h))) for h in headers]
    clipped_rows: list[list[str]] = []
    for row in rows:
        clipped: list[str] = []
        for idx, cell in enumerate(row):
            val = _truncate(str(cell).replace("\n", " "), max_col_width)
            widths[idx] = min(max_col_width, max(widths[idx], len(val)))
            clipped.append(val)
        clipped_rows.append(clipped)

    def _fmt_row(cells: Sequence[str]) -> str:
        parts: list[str] = []
        for idx, cell in enumerate(cells):
            w = widths[idx]
            parts.append(cell.rjust(w) if idx in right else cell.ljust(w))
        return " │ ".join(parts)

    header_line = _fmt_row([_truncate(str(h), widths[i]) for i, h in enumerate(headers)])
    sep_line = "─┼─".join("─" * w for w in widths)
    lines = [header_line, sep_line]
    lines.extend(_fmt_row(row) for row in clipped_rows)
    return lines


def _sorted_experiments(platform: IvalPlatform) -> list[dict[str, Any]]:
    items = platform.list_experiments()
    return sorted(
        items,
        key=lambda item: str(item.get("generated_at", "")),
        reverse=True,
    )


def _experiment_rows(items: Sequence[dict[str, Any]]) -> tuple[list[list[str]], list[str]]:
    rows: list[list[str]] = []
    ids: list[str] = []
    for item in items:
        exp_id = str(item.get("experiment_id", ""))
        metrics = item.get("metrics") or {}
        ids.append(exp_id)
        rows.append(
            [
                exp_id,
                str(item.get("system_id", "")),
                str(item.get("dataset_id", "")),
                str(item.get("status", "")),
                format_metric(metrics.get("recall_at_k"), ".3f"),
                format_metric(metrics.get("ndcg_at_k"), ".3f"),
                format_metric(metrics.get("faithfulness"), ".3f"),
                format_metric(metrics.get("latency_p95_ms"), ".1f"),
                format_metric(metrics.get("cost_total_usd"), ".4f"),
            ]
        )
    return rows, ids


def render_overview(platform: IvalPlatform, *, project_id: str = "") -> list[str]:
    """Render workspace summary counts and recent experiments."""
    title = "RAGEval / Ival — Overview"
    if project_id:
        title += f" (project: {project_id})"
    projects = platform.list_projects()
    systems = platform.systems.list()
    datasets = platform.datasets.list()
    models = platform.list_models(project_id=project_id)
    experiments = _sorted_experiments(platform)

    lines = [title, ""]
    lines.extend(
        format_table(
            ["Projects", "Systems", "Datasets", "Model Profiles", "Experiments"],
            [
                [
                    str(len(projects)),
                    str(len(systems)),
                    str(len(datasets)),
                    str(len(models)),
                    str(len(experiments)),
                ]
            ],
            right_align={0, 1, 2, 3, 4},
        )
    )
    lines.extend(["", "Recent Experiments:"])
    rows, _ = _experiment_rows(experiments[:5])
    lines.extend(
        format_table(
            _EXPERIMENT_HEADERS,
            rows,
            right_align={4, 5, 6, 7, 8},
        )
    )
    return lines


def render_experiments(platform: IvalPlatform) -> tuple[list[str], list[str]]:
    """Render all experiments and return (lines, selectable_experiment_ids)."""
    experiments = _sorted_experiments(platform)
    rows, ids = _experiment_rows(experiments)
    lines = ["Experiments:", ""]
    lines.extend(
        format_table(
            _EXPERIMENT_HEADERS,
            rows,
            right_align={4, 5, 6, 7, 8},
        )
    )
    return lines, ids


def render_leaderboard(
    platform: IvalPlatform,
    *,
    project_id: str = "",
) -> tuple[list[str], list[str]]:
    """Render ranked experiments and Pareto frontier."""
    experiments = platform.list_experiments()
    if not experiments:
        return ["Leaderboard:", "", "No experiments to rank yet."], []
    board = platform.leaderboard(project_id=project_id)
    entries = board.get("entries", [])
    frontier = set(board.get("pareto_frontier", []))
    rows: list[list[str]] = []
    ids: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        exp_id = str(entry.get("experiment_id", ""))
        ids.append(exp_id)
        rows.append(
            [
                str(idx),
                exp_id,
                format_metric(entry.get("score"), ".2f"),
                "PASS" if entry.get("passed") else "FAIL",
                "★" if exp_id in frontier else "",
                format_metric(entry.get("cost_per_query_usd"), ".6f"),
                format_metric(entry.get("latency_p95_ms"), ".2f"),
            ]
        )
    title = "Leaderboard" + (f" (project: {project_id})" if project_id else "")
    lines = [f"{title}:", ""]
    lines.extend(
        format_table(
            ["Rank", "Experiment", "Score", "Gates", "Pareto", "Cost/query $", "p95 ms"],
            rows,
            right_align={0, 2, 5, 6},
        )
    )
    return lines, ids


def render_models(platform: IvalPlatform, *, project_id: str = "") -> list[str]:
    """Render registered model profiles."""
    models = platform.list_models(project_id=project_id)
    rows: list[list[str]] = []
    for item in models:
        spec = item.get("spec") or {}
        params = spec.get("parameters") or {}
        param_parts = [f"{k}={v}" for k, v in sorted(params.items())]
        rows.append(
            [
                str(item.get("id", "")),
                str(item.get("role", "")),
                str(spec.get("provider", "")),
                str(spec.get("model", "")),
                ", ".join(param_parts) or "-",
                str(spec.get("api_key_env", "") or "-"),
            ]
        )
    title = "Model Profiles" + (f" (project: {project_id})" if project_id else "")
    lines = [f"{title}:", ""]
    lines.extend(
        format_table(
            ["ID", "Role", "Provider", "Model", "Parameters", "API Key Env"],
            rows,
        )
    )
    return lines


def render_systems_datasets(platform: IvalPlatform) -> list[str]:
    """Render registered systems and datasets."""
    sys_rows = [
        [
            s.id,
            s.name,
            s.kind,
            s.version,
            ", ".join(s.capabilities),
        ]
        for s in platform.systems.list()
    ]
    ds_rows = [
        [
            d.id,
            d.name,
            d.version,
            str(d.case_count),
            d.corpus_source or "-",
        ]
        for d in platform.datasets.list()
    ]
    lines = ["Systems:", ""]
    lines.extend(format_table(["ID", "Name", "Kind", "Version", "Capabilities"], sys_rows))
    lines.extend(["", "Datasets:", ""])
    lines.extend(
        format_table(
            ["ID", "Name", "Version", "Cases", "Corpus"],
            ds_rows,
            right_align={3},
        )
    )
    return lines


def render_projects(platform: IvalPlatform) -> list[str]:
    """Render registered projects."""
    projects = platform.list_projects()
    rows = [
        [
            str(p.get("id", "")),
            str(p.get("name", "")),
            str(p.get("language", "")),
            str(p.get("rubric_version", "")),
            format_metric(p.get("budget_usd"), ".2f"),
            str(p.get("corpus_source", "")),
        ]
        for p in projects
    ]
    lines = ["Projects:", ""]
    lines.extend(
        format_table(
            ["ID", "Name", "Lang", "Rubric", "Budget $", "Corpus"],
            rows,
            right_align={4},
        )
    )
    return lines


def render_experiment_detail(
    platform: IvalPlatform,
    experiment_id: str,
    *,
    project_id: str = "",
) -> list[str]:
    """Render detailed metrics, models, scorecard, feedback, and cases for one experiment."""
    result = platform.get_experiment(experiment_id)
    card = platform.scorecard(experiment_id, project_id=project_id)
    try:
        feedback = platform.get_feedback(experiment_id)
    except NotFoundError:
        feedback = platform.diagnose(experiment_id)

    gate_status = "PASS" if card.get("passed") else "FAIL"
    lines = [
        f"Experiment {result.experiment_id} ({gate_status} | score={card.get('score', 0):.2f})",
        f"System: {result.config.system_id} | Dataset: {result.config.dataset_id} | "
        f"Status: {result.status} | Duration: {result.duration_ms:.1f} ms",
        "",
        "Models:",
    ]
    model_rows: list[list[str]] = []
    for role_name in ("llm", "embedding", "reranker", "judge"):
        spec = getattr(result.config.models, role_name)
        params = ", ".join(f"{k}={v}" for k, v in sorted(spec.parameters.items())) or "-"
        model_rows.append([role_name, spec.provider, spec.model, params])
    lines.extend(format_table(["Role", "Provider", "Model", "Parameters"], model_rows))

    lines.extend(["", "Metrics:"])
    metric_rows = [[k, format_metric(v, ".4f")] for k, v in sorted(result.metrics.items())]
    lines.extend(format_table(["Metric", "Value"], metric_rows, right_align={1}))

    lines.extend(["", f"Feedback: {feedback.summary}"])
    if feedback.findings:
        for finding in feedback.findings:
            lines.append(
                f"  [{finding.severity.upper()}] {finding.code}: {finding.title} — {finding.detail}"
            )
    else:
        lines.append("  No findings reported.")
    if feedback.next_steps:
        lines.append("Next steps:")
        for step in feedback.next_steps:
            lines.append(f"  - {step}")

    lines.extend(["", f"Cases ({len(result.cases)}):"])
    case_rows = [
        [
            c.case_id,
            c.intent or "-",
            format_metric(c.recall_at_k, ".3f"),
            format_metric(c.ndcg_at_k, ".3f"),
            format_metric(c.faithfulness, ".3f"),
            "yes" if c.abstained else "no",
            format_metric(c.latency_ms, ".1f"),
            format_metric(c.cost_usd, ".4f"),
        ]
        for c in result.cases[:25]
    ]
    lines.extend(
        format_table(
            ["Case", "Intent", "Recall", "nDCG", "Faithful", "Abstain", "Latency ms", "Cost $"],
            case_rows,
            right_align={2, 3, 4, 6, 7},
        )
    )
    if len(result.cases) > 25:
        lines.append(f"... ({len(result.cases) - 25} more cases omitted)")
    return lines


def render_comparison(
    platform: IvalPlatform,
    baseline_id: str,
    candidate_id: str,
) -> list[str]:
    """Render paired comparison deltas and case outcomes."""
    comp = platform.compare(baseline_id, candidate_id)
    lines = [
        f"Comparison: {comp.baseline_id} (baseline) vs {comp.candidate_id} (candidate)",
        "",
    ]
    if comp.case_outcomes:
        outcomes = ", ".join(f"{k}={v}" for k, v in sorted(comp.case_outcomes.items()))
        lines.append(f"Case outcomes: {outcomes}")
        lines.append("")

    improved = set(comp.improvements)
    regressed = set(comp.regressions)
    rows: list[list[str]] = []
    for metric, delta in sorted(comp.deltas.items()):
        status = (
            "improved"
            if metric in improved
            else ("regressed" if metric in regressed else "neutral")
        )
        rows.append([metric, f"{delta:+.4f}", status])
    lines.extend(format_table(["Metric", "Delta", "Status"], rows, right_align={1}))
    return lines


def render_snapshot(
    platform: IvalPlatform,
    *,
    view: TuiView = "overview",
    project_id: str = "",
    experiment_id: str = "",
    baseline_id: str = "",
    candidate_id: str = "",
) -> str:
    """Render any TUI view as a plain formatted string."""
    if view == "overview":
        lines = render_overview(platform, project_id=project_id)
    elif view == "experiments":
        lines, _ = render_experiments(platform)
    elif view == "leaderboard":
        lines, _ = render_leaderboard(platform, project_id=project_id)
    elif view == "models":
        lines = render_models(platform, project_id=project_id)
    elif view == "systems":
        lines = render_systems_datasets(platform)
    elif view == "projects":
        lines = render_projects(platform)
    elif view == "detail":
        if not experiment_id:
            raise ValidationError("--experiment is required for --view detail")
        lines = render_experiment_detail(platform, experiment_id, project_id=project_id)
    elif view == "compare":
        if not baseline_id or not candidate_id:
            raise ValidationError(
                "--baseline and --candidate are required for --view compare"
            )
        lines = render_comparison(platform, baseline_id, candidate_id)
    else:
        raise ValidationError(f"unknown tui view '{view}'")
    return "\n".join(lines)


def _safe_addstr(stdscr: CursesWindow, row: int, col: int, text: str, attr: int = 0) -> None:
    max_y, max_x = stdscr.getmaxyx()
    if row < 0 or row >= max_y or col >= max_x:
        return
    clipped = text[: max(0, max_x - col - 1)]
    if not clipped:
        return
    with contextlib.suppress(curses.error):
        stdscr.addstr(row, col, clipped, attr)


def _render_view_with_selection(
    platform: IvalPlatform,
    view: TuiView,
    *,
    project_id: str,
    experiment_id: str,
    baseline_id: str,
    candidate_id: str,
) -> tuple[list[str], list[str], int]:
    """Return (lines, selectable_ids, header_rows_before_first_item)."""
    if view == "experiments":
        lines, ids = render_experiments(platform)
        return lines, ids, 4
    if view == "leaderboard":
        lines, ids = render_leaderboard(platform, project_id=project_id)
        return lines, ids, 4
    text = render_snapshot(
        platform,
        view=view,
        project_id=project_id,
        experiment_id=experiment_id,
        baseline_id=baseline_id,
        candidate_id=candidate_id,
    )
    return text.splitlines(), [], 0


def _curses_main(
    stdscr: CursesWindow,
    platform: IvalPlatform,
    initial_view: TuiView,
    project_id: str,
    experiment_id: str,
    baseline_id: str,
    candidate_id: str,
) -> None:
    curses.curs_set(0)
    stdscr.keypad(True)
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_GREEN, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        curses.init_pair(4, curses.COLOR_YELLOW, -1)

    view: TuiView = initial_view
    previous_tab: TuiView = "overview"
    selected_idx = 0
    scroll = 0
    marked_baseline = baseline_id
    active_experiment = experiment_id
    active_candidate = candidate_id
    status_msg = ""

    tab_order = [item[1] for item in TAB_VIEWS]

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        if max_y < 6 or max_x < 20:
            _safe_addstr(stdscr, 0, 0, "Terminal too small (q to quit)")
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (ord("q"), ord("Q")):
                return
            continue

        # Header / Tab bar
        col = 0
        for label, tab_view in TAB_VIEWS:
            is_active = view == tab_view
            attr = curses.A_REVERSE | curses.A_BOLD if is_active else curses.A_DIM
            chip = f" {label} "
            _safe_addstr(stdscr, 0, col, chip, attr)
            col += len(chip) + 1
        _safe_addstr(stdscr, 1, 0, "─" * max(1, max_x - 1), curses.color_pair(1))

        try:
            lines, selectable_ids, table_offset = _render_view_with_selection(
                platform,
                view,
                project_id=project_id,
                experiment_id=active_experiment,
                baseline_id=marked_baseline,
                candidate_id=active_candidate,
            )
        except Exception as exc:
            lines = [f"Error: {exc}"]
            selectable_ids = []
            table_offset = 0

        if selectable_ids:
            selected_idx = max(0, min(selected_idx, len(selectable_ids) - 1))
            selected_line = table_offset + selected_idx
        else:
            selected_idx = 0
            selected_line = -1

        body_height = max(1, max_y - 4)
        if selected_line >= 0:
            if selected_line < scroll:
                scroll = selected_line
            elif selected_line >= scroll + body_height:
                scroll = selected_line - body_height + 1
        max_scroll = max(0, len(lines) - body_height)
        scroll = max(0, min(scroll, max_scroll))

        for screen_row in range(body_height):
            line_idx = scroll + screen_row
            if line_idx >= len(lines):
                break
            line = lines[line_idx]
            attr = 0
            if line_idx == selected_line:
                attr = curses.A_REVERSE
            elif "PASS" in line or "improved" in line:
                attr = curses.color_pair(2)
            elif "FAIL" in line or "regressed" in line:
                attr = curses.color_pair(3)
            _safe_addstr(stdscr, 2 + screen_row, 0, line, attr)

        # Footer / Status bar
        _safe_addstr(stdscr, max_y - 2, 0, "─" * max(1, max_x - 1), curses.color_pair(1))
        base_hint = f" | baseline={marked_baseline}" if marked_baseline else ""
        msg_part = f" | {status_msg}" if status_msg else ""
        footer = (
            "1-6:tabs  j/k:move  Enter:detail  m:mark-base  c:compare  "
            f"b:back  r:refresh  q:quit{base_hint}{msg_part}"
        )
        _safe_addstr(stdscr, max_y - 1, 0, footer, curses.color_pair(4))
        stdscr.refresh()

        status_msg = ""
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            return
        if ord("1") <= ch <= ord("6"):
            view = tab_order[ch - ord("1")]
            previous_tab = view
            selected_idx = 0
            scroll = 0
        elif ch in (9, curses.KEY_RIGHT):
            cur = tab_order.index(view) if view in tab_order else 0
            view = tab_order[(cur + 1) % len(tab_order)]
            previous_tab = view
            selected_idx = 0
            scroll = 0
        elif ch in (curses.KEY_BTAB, curses.KEY_LEFT):
            cur = tab_order.index(view) if view in tab_order else 0
            view = tab_order[(cur - 1) % len(tab_order)]
            previous_tab = view
            selected_idx = 0
            scroll = 0
        elif ch in (ord("j"), curses.KEY_DOWN):
            if selectable_ids:
                selected_idx = min(len(selectable_ids) - 1, selected_idx + 1)
            else:
                scroll = min(max_scroll, scroll + 1)
        elif ch in (ord("k"), curses.KEY_UP):
            if selectable_ids:
                selected_idx = max(0, selected_idx - 1)
            else:
                scroll = max(0, scroll - 1)
        elif ch in (10, 13, curses.KEY_ENTER, ord("d")) and selectable_ids:
            previous_tab = view
            active_experiment = selectable_ids[selected_idx]
            view = "detail"
            scroll = 0
        elif ch == ord("m") and selectable_ids:
            marked_baseline = selectable_ids[selected_idx]
            status_msg = f"marked {marked_baseline} as baseline"
        elif ch == ord("c") and selectable_ids:
            target = selectable_ids[selected_idx]
            if not marked_baseline:
                status_msg = "press 'm' on a baseline experiment first"
            elif target == marked_baseline:
                status_msg = "select a different experiment to compare"
            else:
                previous_tab = view
                active_candidate = target
                view = "compare"
                scroll = 0
        elif ch in (ord("b"), 27) and view in {"detail", "compare"}:
            view = previous_tab
            scroll = 0
        elif ch == ord("r"):
            status_msg = "refreshed"


def run_tui(
    platform: IvalPlatform,
    *,
    initial_view: TuiView = "overview",
    project_id: str = "",
    experiment_id: str = "",
    baseline_id: str = "",
    candidate_id: str = "",
    print_only: bool = False,
) -> int:
    """Launch the interactive curses TUI or print a formatted snapshot when non-TTY."""
    if print_only or not (sys.stdout.isatty() and sys.stdin.isatty()):
        print(
            render_snapshot(
                platform,
                view=initial_view,
                project_id=project_id,
                experiment_id=experiment_id,
                baseline_id=baseline_id,
                candidate_id=candidate_id,
            )
        )
        return 0
    if curses is None:
        raise ValidationError(
            "interactive TUI requires the curses module",
            "use --print for non-interactive output",
        )
    curses.wrapper(
        _curses_main,
        platform,
        initial_view,
        project_id,
        experiment_id,
        baseline_id,
        candidate_id,
    )
    return 0
