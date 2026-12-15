"""The argument parser of `useml`: every command and its options."""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="useml", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("paths", help="where every cache goes")
    init_parser = commands.add_parser("init", help="set up this machine and this project")
    init_parser.add_argument("project", nargs="?", default=None)
    init_parser.add_argument("--root", help="the cache root of this machine (a big disk)")
    init_parser.add_argument("--store", help="an existing cache store to use in place")
    init_parser.add_argument("--yes", action="store_true", help="write without asking")
    init_parser.add_argument("--no-machine", action="store_true")
    init_parser.add_argument("--no-project", action="store_true")
    docs_parser = commands.add_parser("docs", help="read the documentation")
    docs_parser.add_argument("topic", nargs="?")
    docs_parser.add_argument("--path", action="store_true", help="print the docs folder")
    skill_parser = commands.add_parser("skill", help="the useml skill for AI coding assistants")
    skill_commands = skill_parser.add_subparsers(dest="skill_command", required=True)
    skill_install = skill_commands.add_parser(
        "install", help="write .claude/skills/useml/SKILL.md in this project (or --user)")
    skill_install.add_argument("--user", action="store_true",
                               help="in ~/.claude/skills: for every project of this user")
    skill_commands.add_parser("status", help="where the skill is installed, and if it is current")
    check_parser = commands.add_parser("check", help="check that everything is in place")
    check_parser.add_argument("--measure", action="store_true",
                               help="also measure the caches left in the home (slow)")
    check_parser.add_argument("--json", action="store_true", help="the checks as JSON")

    hub_parser = commands.add_parser("hub", help="downloads")
    hub_commands = hub_parser.add_subparsers(dest="hub_command", required=True)
    ls_parser = hub_commands.add_parser("ls", help="recorded downloads")
    ls_parser.add_argument("--refresh", action="store_true", help="measure sizes again")
    ls_parser.add_argument("--json", action="store_true")
    get_parser = hub_commands.add_parser("get", help="download and print the path")
    get_parser.add_argument("uri")
    get_parser.add_argument("--dest")
    get_parser.add_argument("--extract", action="store_true")
    get_parser.add_argument("--refresh", action="store_true")
    hub_commands.add_parser("status", help="which layers of the network policy hold")
    scan_parser = hub_commands.add_parser("scan", help="caches left in the home")
    scan_parser.add_argument("--move", action="store_true", help="plan the move")
    scan_parser.add_argument("--apply", action="store_true", help="really move")
    watch_parser = hub_commands.add_parser("watch", help="external network monitor")
    watch_parser.add_argument("--pid", type=int)
    watch_parser.add_argument("--max-connections", type=int, default=3)
    watch_parser.add_argument("--interval", type=float, default=1.0)
    watch_parser.add_argument("--sustained", type=int, default=3)
    watch_parser.add_argument("--no-kill", action="store_true")
    watch_parser.add_argument("--log")
    watch_parser.add_argument("cmd", nargs=argparse.REMAINDER)

    store_parser = commands.add_parser("store", help="the key → value cache")
    store_parser.add_argument("--root", help="another store than the default one")
    store_commands = store_parser.add_subparsers(dest="store_command", required=True)
    store_commands.add_parser("info")
    store_commands.add_parser("spaces")
    usage_parser = store_commands.add_parser("usage")
    usage_parser.add_argument("--days", type=int, default=30)
    check_parser = store_commands.add_parser("check")
    check_parser.add_argument("--deep", action="store_true")
    check_parser.add_argument("--repair", action="store_true")
    gc_parser = store_commands.add_parser("gc")
    gc_parser.add_argument("--max-size")
    gc_parser.add_argument("--older-than", type=float, metavar="DAYS")
    gc_parser.add_argument("--space", action="append")
    gc_parser.add_argument("--include-pinned", action="store_true")
    gc_parser.add_argument("--include-precious", action="store_true")
    gc_parser.add_argument("--apply", action="store_true")
    move_parser = store_commands.add_parser("move")
    move_parser.add_argument("destination")
    move_parser.add_argument("--delete-source", action="store_true")
    unpin_parser = store_commands.add_parser("unpin")
    unpin_parser.add_argument("owner")

    data_parser = commands.add_parser("data", help="processed datasets")
    data_commands = data_parser.add_subparsers(dest="data_command", required=True)
    data_commands.add_parser("ls")
    data_commands.add_parser("tables")
    info_parser = data_commands.add_parser("info")
    info_parser.add_argument("name")
    data_commands.add_parser("jobs")
    follow_parser = data_commands.add_parser("follow")
    follow_parser.add_argument("job")
    rm_parser = data_commands.add_parser("rm")
    rm_parser.add_argument("name")
    rm_parser.add_argument("--table", action="store_true")

    datasets_parser = commands.add_parser("datasets", help="datasets and their drivers")
    datasets_commands = datasets_parser.add_subparsers(dest="datasets_command", required=True)
    datasets_commands.add_parser("ls")
    info_dataset = datasets_commands.add_parser("info")
    info_dataset.add_argument("name")
    info_dataset.add_argument("--split")
    prepare_dataset = datasets_commands.add_parser("prepare")
    prepare_dataset.add_argument("name")
    prepare_dataset.add_argument("--force", action="store_true")
    check_dataset = datasets_commands.add_parser("check")
    check_dataset.add_argument("name")

    settings_parser = commands.add_parser("settings", help="read and edit the machine config")
    settings_commands = settings_parser.add_subparsers(dest="settings_command", required=True)
    settings_commands.add_parser("show")
    get_setting = settings_commands.add_parser("get")
    get_setting.add_argument("key")
    set_setting = settings_commands.add_parser("set")
    set_setting.add_argument("key")
    set_setting.add_argument("value")
    unset_setting = settings_commands.add_parser("unset")
    unset_setting.add_argument("key")
    edit_settings = settings_commands.add_parser("edit", help="walk the settings, then check")
    edit_settings.add_argument("section", nargs="?",
                               help="root, store, data, datasets, exp, hub, env or monitor")

    project_parser = commands.add_parser("project", help="this project: methods, datasets, runs")
    project_commands = project_parser.add_subparsers(dest="project_command", required=True)
    project_commands.add_parser("show", help="the declaration and what was run here")
    project_commands.add_parser("runs", help="every ended run: method, factors, results")
    export_parser = project_commands.add_parser("export", help="datasets, methods, runs")
    export_parser.add_argument("--format", choices=["md", "json"], default="md")
    export_parser.add_argument("--anonymous", action="store_true",
                               help="no names of methods, experiences, notes or cites")
    paper_parser = project_commands.add_parser(
        "paper", help="the runs behind a table of the paper (tags paper=…), and the table")
    paper_parser.add_argument("table", nargs="?", help="its name (default: list the tables)")
    paper_parser.add_argument("--latex", action="store_true")
    paper_parser.add_argument("--markdown", action="store_true")
    paper_parser.add_argument("--json", action="store_true")
    paper_parser.add_argument("--anonymous", action="store_true",
                              help="double blind: no cites, our methods called Ours")
    paper_parser.add_argument("--results", help="the result keys to show, comma-separated")
    project_commands.add_parser("ls", help="the projects of this repository (one per useml.toml)")
    init_project = project_commands.add_parser(
        "init", help="propose a [project] from the experiences that exist; --yes writes it")
    init_project.add_argument("--yes", action="store_true")
    init_project.add_argument("--name")
    describe_project = project_commands.add_parser("describe", help="set the description")
    describe_project.add_argument("text")
    focus_project = project_commands.add_parser("focus", help="the method you work on now")
    focus_project.add_argument("method")
    method_parser = project_commands.add_parser("method", help="add, change or remove a method")
    method_commands = method_parser.add_subparsers(dest="method_command", required=True)
    for verb in ("add", "set"):
        verb_parser = method_commands.add_parser(verb)
        verb_parser.add_argument("name")
        verb_parser.add_argument("--description", "-d")
        verb_parser.add_argument("--status", "-s", help="free text: idea, active, reference…")
        verb_parser.add_argument("--experiences", "-e", nargs="*", metavar="GLOB",
                                 help="names of its experiences (globs)")
        verb_parser.add_argument("--result", "-r", metavar="KEY",
                                 help="the result its runs are ranked by (e.g. evaluate.f1)")
    method_commands.add_parser("rm").add_argument("name")
    phase_parser = project_commands.add_parser(
        "phase", help="put steps in a phase: datasets, processing, modeling, training, evaluation, custom")
    phase_parser.add_argument("phase")
    phase_parser.add_argument("globs", nargs="*", metavar="GLOB",
                              help="step names or module:function (none: back to the default)")
    protocol_parser = project_commands.add_parser(
        "protocol", help="evaluation or processing protocols: the same for every model")
    protocol_commands = protocol_parser.add_subparsers(dest="protocol_command", required=True)
    protocol_commands.add_parser("show", help="the declared protocols")
    for verb in ("add", "set"):
        verb_parser = protocol_commands.add_parser(verb)
        verb_parser.add_argument("name")
        verb_parser.add_argument("--function", "-f", help="module:function that runs it")
        verb_parser.add_argument("--kind", "-k", choices=["evaluation", "processing"])
        verb_parser.add_argument("--arg", "-a", action="append", default=[], metavar="KEY=VALUE",
                                 help="a fixed argument (TOML value: 300, \"test\", [1, 2]); KEY= removes it")
        verb_parser.add_argument("--metric", "-m", action="append", metavar="NAME",
                                 help="a metric of its table, the main one first")
        verb_parser.add_argument("--benchmark", "-b", action="append", metavar="GLOB",
                                 help="the benchmarks it covers")
        verb_parser.add_argument("--description", "-d")
    protocol_commands.add_parser("rm").add_argument("name")
    dataset_parser = project_commands.add_parser("dataset", help="add or remove datasets")
    dataset_commands = dataset_parser.add_subparsers(dest="dataset_command", required=True)
    dataset_commands.add_parser("add").add_argument("names", nargs="+")
    dataset_commands.add_parser("rm").add_argument("names", nargs="+")
    card_parser = project_commands.add_parser(
        "card", help="describe a dataset or a benchmark for the dashboard: what it is, an example")
    card_parser.add_argument("name", help="the dataset or benchmark, as the dashboard names it")
    from ..projects import CARD_FIELDS, CARD_USES
    card_help = {"use": f"one of {', '.join(CARD_USES)}", "kind": "image, text, audio, video, graph, "
                 "molecule, protein, table, time-series, synthetic…", "example": "one record, written out",
                 "image": "the URL of an example image (public)", "task": "a benchmark: what the model must do",
                 "dataset": "a benchmark: the dataset it is measured on"}
    for field_name in CARD_FIELDS:
        card_parser.add_argument(f"--{field_name}", help=card_help.get(field_name, "\"\" removes it"))
    card_parser.add_argument("--rm", action="store_true", help="remove the card")
    project_commands.add_parser(
        "cards", help="read the cards of the datasets from their drivers (with a few real "
                      "records), for the dashboard: run it in the project's environment")
    scores_parser = project_commands.add_parser(
        "scores", help="which result keys are benchmark scores: patterns, declared rather than guessed")
    scores_parser.add_argument("action", nargs="?", choices=["list", "add", "rm", "check"], default="list")
    scores_parser.add_argument("patterns", nargs="*",
                               help='add: "report.{benchmark}/{task}.{metric}" (other {names} are settings; '
                                    '" @ <run name pattern>" to read parts of the run\'s name); rm: its number')
    scores_parser.add_argument("--local", action="store_true", help="check: this machine's runs only")
    hidden_parser = project_commands.add_parser(
        "not-bench", help="result keys that are not benchmarks (globs: train*, splits)")
    hidden_parser.add_argument("action", choices=["add", "rm"])
    hidden_parser.add_argument("globs", nargs="+")

    info_common = argparse.ArgumentParser(add_help=False)
    info_common.add_argument("--local", action="store_true", default=argparse.SUPPRESS,
                             help="this machine only")
    info_common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                             help="the data, unformatted")
    info_parser = commands.add_parser(
        "info", parents=[info_common],
        help="runs, projects, machines in few words (for you or an AI); read only")
    info_commands = info_parser.add_subparsers(dest="info_command")
    info_project = info_commands.add_parser("project", parents=[info_common],
                                            help="methods, running runs, runs, links")
    info_project.add_argument("--factors", type=int, default=10, help="factor columns shown")
    info_project.add_argument("-f", "--family", help="with -m: the family of runs (first part of their names)")
    info_project.add_argument("name")
    info_project.add_argument("-m", "--method")
    info_project.add_argument("-r", "--result", help="the result runs are ranked by")
    info_project.add_argument("--limit", type=int, default=25)
    info_project.add_argument("--benchmarks", action="store_true", help="the project's benchmarks")
    info_project.add_argument("--datasets", action="store_true", help="the project's datasets and their cards")
    info_bench = info_commands.add_parser("bench", parents=[info_common],
                                          help="a benchmark: one row per model at its best run")
    info_bench.add_argument("name", help="the project")
    info_bench.add_argument("benchmark")
    info_bench.add_argument("--metrics", type=int, default=6)
    info_code = info_commands.add_parser("code", parents=[info_common],
                                         help="a block declared with @useml.block: its versions, its source")
    info_code.add_argument("name", help="the project")
    info_code.add_argument("block", help="its name (ranker), its class or its hash")
    info_code.add_argument("--against", help="another version's hash: show what changed")
    info_protocol = info_commands.add_parser("protocol", parents=[info_common],
                                             help="a protocol's table: every model evaluated alike")
    info_protocol.add_argument("name", help="the project")
    info_protocol.add_argument("protocol")
    info_run = info_commands.add_parser("run", parents=[info_common],
                                        help="one kept run (id prefix or experience name)")
    info_run.add_argument("ref")
    info_run.add_argument("-p", "--project")
    info_run.add_argument("--code", action="store_true", help="its declaration as Python")
    info_run.add_argument("--configs", action="store_true", help="the YAML of its configs")
    info_exp = info_commands.add_parser("exp", parents=[info_common],
                                        help="an experience now: <machine>:<name>")
    info_exp.add_argument("ref")
    info_exp.add_argument("--log", type=int, default=15, help="log lines (0: none)")
    info_machine = info_commands.add_parser("machine", parents=[info_common],
                                            help="resources and useml health")
    info_machine.add_argument("ref")
    commands.add_parser("mcp", help="an MCP server (stdio) giving AI assistants the info views")

    daemon_parser = commands.add_parser("daemon", help="one useml per machine, in the background")
    daemon_commands = daemon_parser.add_subparsers(dest="daemon_command", required=True)
    daemon_add = daemon_commands.add_parser("add", help="register a project (default: the current one)")
    daemon_add.add_argument("folder", nargs="?")
    daemon_remove = daemon_commands.add_parser("remove", help="forget a project (its files stay)")
    daemon_remove.add_argument("folder")
    daemon_commands.add_parser("ls", help="the registered projects")
    for name, text in (("start", "start it (once per machine)"), ("stop", "stop it"),
                       ("restart", "stop, then start"), ("status", "what it does"),
                       ("install", "start it with the machine (systemd --user / launchd)"),
                       ("uninstall", "no longer start it with the machine")):
        daemon_commands.add_parser(name, help=text)
    daemon_logs = daemon_commands.add_parser("logs", help="the end of its log")
    daemon_logs.add_argument("-n", "--lines", type=int, default=40)

    monitor_parser = commands.add_parser("monitor", help="the private dashboard and its agent")
    monitor_commands = monitor_parser.add_subparsers(dest="monitor_command", required=True)
    snapshot_parser = monitor_commands.add_parser("snapshot")
    snapshot_parser.add_argument("--light", action="store_true")
    serve_parser = monitor_commands.add_parser("serve")
    serve_parser.add_argument("--port", type=int, default=8765)
    view_parser = monitor_commands.add_parser(
        "view", help="the private Space's dashboard on 127.0.0.1, without signing in (read only)")
    view_parser.add_argument("--port", type=int, default=8790)
    view_parser.add_argument("--html", help="serve this page instead (a page being written)")
    deploy_parser = monitor_commands.add_parser("deploy")
    deploy_parser.add_argument("--space", help="owner/name (default: <you>/useml-monitor)")
    deploy_parser.add_argument("--no-history", action="store_true",
                               help="no private dataset for the records of finished runs")
    for name in ("start", "stop", "status"):
        monitor_commands.add_parser(name, help=f"= useml daemon {name}")
    monitor_commands.add_parser("resend", help="send every run record again (fills old ones)")
    code_parser = monitor_commands.add_parser(
        "code", help="send the source of the blocks declared with @useml.block (off by default)")
    code_parser.add_argument("state", choices=["on", "off", "status"])
    examples_parser = monitor_commands.add_parser(
        "examples", help="send a few real records of each dataset, for its card (on by default)")
    examples_parser.add_argument("state", choices=["on", "off", "status"])

    config_parser = commands.add_parser("config", help="YAML configs")
    config_commands = config_parser.add_subparsers(dest="config_command", required=True)
    config_commands.add_parser("ls")
    show_parser = config_commands.add_parser("show")
    show_parser.add_argument("name")
    show_parser.add_argument("overrides", nargs="*", help="key.sub=value")
    show_parser.add_argument("--kind")
    describe_parser = config_commands.add_parser("describe")
    describe_parser.add_argument("name")
    describe_parser.add_argument("--kind")
    find_parser = config_commands.add_parser("find")
    find_parser.add_argument("hash")
    catalogue_parser = config_commands.add_parser(
        "catalogue", help="every config, run or not: its type, what it reads, who reads it")
    catalogue_parser.add_argument("--kind", action="append", help="only this kind (repeatable)")
    catalogue_parser.add_argument("--resolve", action="store_true",
                                  help="import the types: which ones are blocks")
    catalogue_parser.add_argument("--json", action="store_true")

    exp_parser = commands.add_parser("exp", help="experiences")
    exp_commands = exp_parser.add_subparsers(dest="exp_command", required=True)
    exp_commands.add_parser("ls")
    import_parser = exp_commands.add_parser(
        "import", help="adopt the experiences of the former system (left untouched)")
    import_parser.add_argument("folder", nargs="?", default=None,
                               help="where they are (default: the experiences folder)")
    import_parser.add_argument("--prefix", default="legacy")
    import_parser.add_argument("--again", action="store_true",
                               help="adopt again those already adopted")
    import_parser.add_argument("--dry-run", action="store_true")
    import_parser.add_argument("--store", metavar="SPACE", action="append",
                               help="also the JSON cells of this store space, as one run")
    adopt_parser = exp_commands.add_parser(
        "adopt", help="read one folder of another system as a useml experience")
    adopt_parser.add_argument("folder")
    adopt_parser.add_argument("--name")
    adopt_parser.add_argument("--output", action="append", metavar="STEP=PATH",
                              help="a step and the file or folder it points to (repeatable)")
    adopt_parser.add_argument("--config", help="the config the weights are loaded into")
    adopt_parser.add_argument("--method")
    for command in ("show", "follow", "log", "run", "rerun", "stop", "why", "attach", "stack",
                    "bundle", "verify"):
        sub = exp_commands.add_parser(command)
        sub.add_argument("name")
        if command == "bundle":
            sub.add_argument("-o", "--output")
            sub.add_argument("--data", default="auto", choices=("auto", "rows", "none"))
            sub.add_argument("--archive", action="store_true")
            sub.add_argument("--checkpoints", action="store_true")
            sub.add_argument("--partial", action="store_true")
        if command == "log":
            sub.add_argument("-n", type=int, default=40)
        if command in ("run", "rerun"):
            sub.add_argument("--no-follow", action="store_true")
        if command == "rerun":
            sub.add_argument("step", nargs="?", default=None,
                             help="this step and the ones that read it (default: all)")
        if command == "stop":
            sub.add_argument("--now", action="store_true")

    return parser
