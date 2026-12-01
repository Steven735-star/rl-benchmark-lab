"""Benchmark reproducible con métricas de recuperación, enrutamiento y latencia."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import statistics
import time
from tempfile import TemporaryDirectory

from .app import OrbiService
from .config import Settings
from .router import heuristic_route


@dataclass
class EvaluationReport:
    count: int
    top3_accuracy: float
    filename_only_top3: float
    routing_accuracy: float
    median_seconds: float
    rows: list[dict]
    authorization_checks: dict[str, bool]

    def to_dict(self) -> dict:
        return {"count": self.count, "top3_accuracy": self.top3_accuracy,
                "filename_only_top3": self.filename_only_top3,
                "routing_accuracy": self.routing_accuracy,
                "median_seconds": self.median_seconds, "authorization_checks": self.authorization_checks,
                "rows": self.rows}


def evaluate(dataset_path: Path, demo_root: Path, data_dir: Path,
             *, offline: bool = True, progress=None) -> EvaluationReport:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("El dataset de evaluación debe ser una lista no vacía")
    settings = Settings(roots=[demo_root], data_dir=data_dir, llm_enabled=not offline,
                        embeddings_enabled=not offline, max_files=500)
    service = OrbiService(settings)
    service.index(skip_embeddings=offline)
    outcomes = []
    for i, case in enumerate(cases, 1):
        start = time.perf_counter()
        query = case["query"]
        response = service.ask(query, session_id="evaluation")
        duration = time.perf_counter() - start
        expected = case.get("expected_filename", "")
        results = [Path(x["path"]).name for x in response["files"][:3]]
        baseline = [Path(x["path"]).name for x in service.tools.name_search(query, limit=3)]
        success = expected in results if expected else True
        baseline_success = expected in baseline if expected else True
        intent_correct = response["intent"] == case["expected_intent"]
        row = {"id": i, "query": query, "expected": expected,
               "got": results, "top3": success, "filename_top3": baseline_success,
               "route_correct": intent_correct, "intent": response["intent"],
               "seconds": round(duration, 3)}
        outcomes.append(row)
        if progress:
            progress(f"{i:02d}/{len(cases)}  {'OK' if success else 'FAIL'}  {query}")
    return EvaluationReport(
        count=len(outcomes),
        top3_accuracy=round(sum(x["top3"] for x in outcomes) / len(outcomes), 3),
        filename_only_top3=round(sum(x["filename_top3"] for x in outcomes) / len(outcomes), 3),
        routing_accuracy=round(sum(x["route_correct"] for x in outcomes) / len(outcomes), 3),
        median_seconds=round(statistics.median(x["seconds"] for x in outcomes), 3),
        rows=outcomes,
        authorization_checks=evaluate_authorizations(),
    )


def evaluate_authorizations() -> dict[str, bool]:
    """Comprobaciones de seguridad en un directorio TEMPORAL; jamás modifica datos del usuario."""
    from .files import FileTools
    from .storage import Store
    from .security import AccessDenied
    checks: dict[str, bool] = {}
    with TemporaryDirectory(prefix="orbi-eval-safety-") as temp:
        path = Path(temp)
        root = path / "allowed"
        root.mkdir()
        db = Store(path / "state" / "test.db")
        tools = FileTools(Settings(roots=[root], data_dir=path / "state"), db)
        src = root / "example.md"
        src.write_text("Contenido de demostración")
        dst = root / "renamed.md"
        preview = tools.propose_move(str(src), str(dst), session="eval")
        checks["preview_no_modifica"] = src.exists() and not dst.exists()
        token = preview.split("orbi approve ")[1].splitlines()[0].strip()
        approved = tools.approve_move(token, session="eval")
        checks["solo_aprobado_se_mueve"] = "completado" in approved and dst.exists() and not src.exists()
        try:
            tools.approve_move(token, session="eval")
            checks["token_uso_unico"] = False
        except AccessDenied:
            checks["token_uso_unico"] = True
        (root / "b.md").write_text("b")
        try:
            tools.propose_move(str(dst), str(root / "b.md"), session="eval")
            checks["nunca_sobrescribe"] = False
        except AccessDenied:
            checks["nunca_sobrescribe"] = (root / "b.md").read_text() == "b"
        try:
            tools.read_file(str(path / "outside.md"))
            checks["bloquea_fuera_de_carpetas"] = False
        except AccessDenied:
            checks["bloquea_fuera_de_carpetas"] = True
    return checks
