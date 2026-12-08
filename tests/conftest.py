"""Shared pytest fixtures."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from polecat_rt import database as db


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A freshly built, isolated database (never touches ``data/``)."""
    return db.build_database(tmp_path_factory.mktemp("db") / "materials_propellants.db")


@pytest.fixture
def conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = db.connect(db_path)
    try:
        yield connection
    finally:
        connection.close()
