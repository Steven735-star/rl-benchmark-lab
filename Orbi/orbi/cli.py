"""Comandos públicos: instalar, configurar, indexar, conversar y evaluar Orbi."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from .config import load_settings, save_settings
from .models import ModelManager


def doctor(settings) -> None:
    model = ModelManager(settings)
    available = model.available_models()
    print("ORBI — Diagnóstico local")
    print(f"  Ubuntu / sesión gráfica : {os.environ.get('XDG_SESSION_TYPE', 'desconocida')}")
    print(f"  Carpetas autorizadas   : {len(settings.roots)}")
    for root in settings.roots:
        print(f"    - {root} {'[OK]' if root.is_dir() else '[NO EXISTE]'}")
    print(f"  Base de datos          : {settings.db_path}")
    print(f"  Ollama disponible      : {'sí' if available else 'sin conexión o sin modelos'}")
    for name in (settings.llm_model, settings.fallback_model, settings.embedding_model):
        print(f"    {name}: {'instalado' if name in available else 'NO instalado'}")
    try:
        with open('/proc/meminfo', encoding='utf-8') as fh:
            info = dict(x.split(':', 1) for x in fh if ':' in x)
        print(f"  RAM física             : {int(info['MemTotal'].strip().split()[0]) / 1048576:.1f} GiB")
    except (OSError, KeyError):
        pass
    print("  Atención: la burbuja puede estar restringida en Wayland.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orbi", description="Orbi — agente de archivos 100 % local")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Revisar modelos, carpetas, RAM y servidor Ollama")
    config = commands.add_parser("config", help="Configurar carpetas y modelos")
    config.add_argument("operation", choices=["show", "add-root", "remove-root", "model", "fallback", "embedding"])
    config.add_argument("value", nargs="?")
    index = commands.add_parser("index", help="Indexar archivos con embeddings o solo texto")
    index.add_argument("--offline", action="store_true", help="No llamar a Ollama; índice léxico")
    ask = commands.add_parser("ask", help="Preguntar a Orbi")
    ask.add_argument("question", nargs="+", help="Pregunta entre comillas")
    ask.add_argument("--offline", action="store_true", help="Sin LLM ni embeddings nuevos")
    ask.add_argument("--session", default="personal")
    chat = commands.add_parser("chat", help="Chat interactivo desde terminal")
    chat.add_argument("--offline", action="store_true")
    chat.add_argument("--session", default="personal")
    commands.add_parser("list", help="Listar archivos permitidos")
    move = commands.add_parser("propose-move", help="Vista previa de traslado; no modifica todavía")
    move.add_argument("source")
    move.add_argument("destination")
    approve = commands.add_parser("approve", help="Aprobar el traslado previamente propuesto")
    approve.add_argument("token")
    history = commands.add_parser("history", help="Ver últimos mensajes")
    history.add_argument("--session", default="personal")
    gui = commands.add_parser("gui", help="Abrir aplicación PySide6")
    gui.add_argument("--bubble", action="store_true", help="Mostrar burbuja cuando X11 lo permite")
    ev = commands.add_parser("evaluate", help="Benchmark sintético reproducible")
    ev.add_argument("--live", action="store_true", help="Usar modelos Ollama (por defecto: offline)")
    ev.add_argument("--output", type=Path, help="Ruta JSON de resultados")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    if args.command == "doctor":
        doctor(settings)
        return 0
    if args.command == "config":
        if args.operation == "show":
            print(json.dumps(settings.public_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.value is None:
            print("Falta valor para la configuración solicitada", file=sys.stderr)
            return 2
        if args.operation in ("add-root", "remove-root"):
            root = Path(args.value).expanduser().resolve()
            if args.operation == "add-root":
                if not root.is_dir():
                    print("La carpeta debe existir antes de autorizarla", file=sys.stderr)
                    return 2
                if root not in settings.roots:
                    settings.roots.append(root)
            else:
                settings.roots = [p for p in settings.roots if p != root]
        else:
            field = {"model": "llm_model", "fallback": "fallback_model", "embedding": "embedding_model"}[args.operation]
            setattr(settings, field, args.value)
        print(f"Configuración guardada: {save_settings(settings)}")
        return 0
    if args.command == "gui":
        try:
            from .gui import launch
            return launch(settings, bubble=args.bubble)
        except ImportError as exc:
            print(f"La interfaz requiere PySide6: pip install -e '.[desktop]' ({exc})", file=sys.stderr)
            return 2
    try:
        if args.command in {"index", "ask", "chat", "evaluate"}:
            if getattr(args, "offline", False):
                settings.llm_enabled = False
                settings.embeddings_enabled = False
            from .app import OrbiService
            if args.command == "evaluate":
                from .evaluation import evaluate
                demo_root = Path(__file__).resolve().parents[1] / "examples" / "demo_files"
                dataset = Path(__file__).resolve().parents[1] / "examples" / "eval_cases.json"
                if not dataset.exists():
                    print("No se encuentra examples/eval_cases.json; instala desde el ZIP del proyecto.", file=sys.stderr)
                    return 2
                report = evaluate(dataset, demo_root, settings.data_dir / "evaluation", offline=not args.live,
                                  progress=print)
                output = args.output or (settings.data_dir / f"evaluation_{datetime.now():%Y%m%d_%H%M%S}.json")
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"Top-3 híbrido: {report.top3_accuracy:.1%} | solo nombre: {report.filename_only_top3:.1%} | "
                      f"routing: {report.routing_accuracy:.1%} | mediana: {report.median_seconds}s")
                checks = report.authorization_checks
                print(f"Seguridad: {sum(checks.values())}/{len(checks)} verificaciones aprobadas")
                print(f"Informe: {output}")
                return 0
            service = OrbiService(settings)
            if args.command == "index":
                stat = service.index(skip_embeddings=args.offline, progress=print)
                print(json.dumps(stat, ensure_ascii=False, indent=2))
                return 0 if not stat["errors"] else 1
            if args.command == "ask":
                print(service.ask(" ".join(args.question), args.session)["reply"])
                return 0
            if args.command == "chat":
                print("Orbi | salir: /salir | ayuda: /ayuda")
                while True:
                    try:
                        question = input("\nTú > ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nHasta luego.")
                        return 0
                    if question in {"/salir", "/exit", "exit", "quit"}:
                        return 0
                    if not question:
                        continue
                    print("\nOrbi > " + service.ask("ayuda" if question == "/ayuda" else question,
                                                  args.session)["reply"])
        from .files import FileTools
        from .storage import Store
        store = Store(settings.db_path)
        tools = FileTools(settings, store)
        if args.command == "list":
            print(tools.list_files())
        elif args.command == "propose-move":
            print(tools.propose_move(args.source, args.destination, "personal"))
        elif args.command == "approve":
            print(tools.approve_move(args.token, "personal"))
        elif args.command == "history":
            for msg in store.history(args.session, 16):
                print(f"{msg['role'].upper()}> {msg['content'][:1400]}\n")
        return 0
    except Exception as exc:
        print(f"Orbi: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
