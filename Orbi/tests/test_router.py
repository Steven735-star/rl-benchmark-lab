import pytest
from orbi.router import heuristic_route


@pytest.mark.parametrize("message,intent", [
    ("Busca documento de Poisson", "search"),
    ("¿Qué dice este PDF de Poisson?", "qa"),
    ("Abre el segundo", "open"),
    ("Mueve /a.txt -> /b.txt", "move"),
    ("Lista los archivos", "list"),
    ("ayuda", "help"),
    ("Encuentra el notebook", "search"),
    ("Explica este archivo", "qa"),
])
def test_routes(message, intent):
    assert heuristic_route(message).intent == intent


def test_move_arguments():
    route = heuristic_route("Mueve /home/paul/data/a.md -> /home/paul/data/b.md")
    assert route.target == "/home/paul/data/a.md"
    assert route.destination == "/home/paul/data/b.md"
