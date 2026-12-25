"""Exemple de graphe externe : occupation des disques d'un hôte de l'inventaire.

Lecture seule : une seule commande `df`, sans sudo. Si un système de fichiers dépasse le seuil,
le graphe s'arrête pour qu'un approver prenne acte de l'alerte (validation = « pris en compte »,
rejet = « ignoré »). Aucune action n'est exécutée sur la cible.

Sert de modèle : formulaire (champ « Nom du serveur » + suggestions), inventaire et SSH partagés
avec linux_updates, validation humaine via interrupt().
"""

from typing import Annotated, Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import Field

from app.config import get_settings
from app.linux.inventory import load_inventory
from app.linux.pkg import Command
from app.linux.ssh import connect

DESCRIPTION = "Exemple : occupation des disques d'un hôte (lecture seule), alerte à valider au-delà de 85 %"

THRESHOLD = 85  # % d'occupation au-delà duquel une alerte est levée

# Systèmes de fichiers virtuels ignorés ; -P : format POSIX sur une ligne, -k : blocs de 1 Kio
DF = Command(("df", "-P", "-k", "-x", "tmpfs", "-x", "devtmpfs", "-x", "overlay", "-x", "squashfs", "-x", "efivarfs"))


class InputState(TypedDict):
    host: Annotated[str, Field(title="Nom du serveur", description="Hôte déclaré dans l'inventaire", min_length=1)]


class State(InputState):
    filesystems: NotRequired[list[dict]]
    alerts: NotRequired[list[dict]]
    approved: NotRequired[bool]
    comment: NotRequired[str]
    reviewer: NotRequired[str]
    result: NotRequired[str]


def input_suggestions() -> dict[str, list[str]]:
    return {"host": sorted(load_inventory(get_settings().linux_inventory_path))}


def parse_df(output: str) -> list[dict]:
    rows = []
    for line in output.splitlines()[1:]:  # 1re ligne : en-tête
        parts = line.split(None, 5)
        if len(parts) != 6 or not parts[4].endswith("%"):
            continue
        device, size_kib, used_kib, avail_kib, pct, mount = parts
        rows.append({
            "mount": mount,
            "device": device,
            "size_gib": round(int(size_kib) / 1024**2, 1),
            "avail_gib": round(int(avail_kib) / 1024**2, 1),
            "used_pct": int(pct.rstrip("%")),
        })
    return sorted(rows, key=lambda r: r["used_pct"], reverse=True)


async def collect(state: State) -> dict:
    """Vérifie que le serveur est dans l'inventaire, s'y connecte en SSH et lance une seule commande
    en lecture seule (df, sans sudo) pour mesurer l'occupation des systèmes de fichiers."""
    s = get_settings()
    hosts = load_inventory(s.linux_inventory_path)
    host = hosts.get(state["host"])
    if host is None:
        raise ValueError(f"Hôte {state['host']!r} absent de l'inventaire (disponibles : {', '.join(sorted(hosts))})")
    async with connect(host, s.ssh_key_path, s.ssh_known_hosts_path, s.ssh_connect_timeout, s.ssh_command_timeout) as runner:
        r = await runner.run(DF)
    if r.rc != 0:
        raise RuntimeError(f"df a échoué (rc={r.rc}) : {r.stderr.strip()[:500]}")
    filesystems = parse_df(r.stdout)
    return {"filesystems": filesystems, "alerts": [f for f in filesystems if f["used_pct"] >= THRESHOLD]}


def summary(fs: list[dict]) -> str:
    return "\n".join(f"{f['mount']} : {f['used_pct']} % ({f['avail_gib']} Gio libres sur {f['size_gib']})" for f in fs)


def route_after_collect(state: State) -> Literal["human_review", "ok"]:
    return "human_review" if state["alerts"] else "ok"


def ok(state: State) -> dict:
    """Aucun système de fichiers au-delà du seuil : résumé, et fin sans validation."""
    return {"result": f"{state['host']} : aucun système de fichiers au-delà de {THRESHOLD} %.\n{summary(state['filesystems'])}"}


def human_review(state: State) -> dict:
    """Au moins un système de fichiers dépasse le seuil : attend qu'un approver prenne acte de
    l'alerte (validation) ou l'ignore (rejet). Aucune action n'est exécutée sur le serveur."""
    decision = interrupt({
        "question": f"{len(state['alerts'])} système(s) de fichiers au-delà de {THRESHOLD} % sur {state['host']}. "
                    "Prendre en compte l'alerte ?",
        "proposal": f"Au-delà du seuil :\n{summary(state['alerts'])}\n\nTous :\n{summary(state['filesystems'])}\n\n"
                    "Aucune action ne sera exécutée sur le serveur.",
    })
    approved = bool(decision.get("approved"))
    return {
        "approved": approved,
        "comment": decision.get("comment", ""),
        "reviewer": decision.get("reviewer", ""),
        "result": f"Alerte {'prise en compte' if approved else 'ignorée'} : "
                  + ", ".join(f"{a['mount']} {a['used_pct']} %" for a in state["alerts"]),
    }


def build() -> StateGraph:
    g = StateGraph(State, input_schema=InputState)
    g.add_node(collect)
    g.add_node(ok)
    g.add_node(human_review)
    g.add_edge(START, "collect")
    g.add_conditional_edges("collect", route_after_collect)
    g.add_edge("ok", END)
    g.add_edge("human_review", END)
    return g
