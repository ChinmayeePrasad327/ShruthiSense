
import json
import os
import re
import uuid

from pathlib import Path

from app.config import settings
from app.core.serialization import to_json_safe


class AnalysisStorageService:

    def __init__(self, storage_dir=None):

        self.storage_dir = Path(
            storage_dir or settings.analyses_dir
        ).resolve()

        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================
    # VALIDATE ANALYSIS IDENTIFIER
    # =========================================

    def validate_analysis_id(
        self,
        analysis_id: str
    ):

        if not isinstance(analysis_id, str):

            raise ValueError(
                "Invalid analysis identifier."
            )

        if not re.fullmatch(
            r"[a-f0-9]{32}",
            analysis_id
        ):

            raise ValueError(
                "Invalid analysis identifier."
            )

        return analysis_id

    # =========================================
    # RESOLVE RESULT PATH
    # =========================================

    def resolve_path(
        self,
        analysis_id: str
    ):

        self.validate_analysis_id(analysis_id)

        path = (
            self.storage_dir
            / f"{analysis_id}.json"
        )

        if path.is_symlink():

            raise ValueError(
                "Invalid analysis storage path."
            )

        if path.resolve().parent != self.storage_dir:

            raise ValueError(
                "Invalid analysis storage path."
            )

        return path

    # =========================================
    # SAVE ANALYSIS RESULT
    # =========================================

    def save_result(
        self,
        analysis_id: str,
        result: dict
    ):

        destination = self.resolve_path(
            analysis_id
        )

        if destination.exists():

            raise FileExistsError(
                "Analysis result already exists."
            )

        temporary_path = (
            self.storage_dir
            / f"{analysis_id}_{uuid.uuid4().hex}.part"
        )

        try:

            safe_result = to_json_safe(result)

            with temporary_path.open(
                "x",
                encoding="utf-8"
            ) as file:

                json.dump(
                    safe_result,
                    file,
                    ensure_ascii=False,
                    allow_nan=False
                )

                file.flush()

                os.fsync(file.fileno())

            os.replace(
                temporary_path,
                destination
            )

            return {
                "analysis_id": analysis_id,
                "file_path": str(destination),
                "size_bytes": (
                    destination.stat().st_size
                )
            }

        finally:

            if temporary_path.exists():

                temporary_path.unlink()

    # =========================================
    # LOAD ANALYSIS RESULT
    # =========================================

    def load_result(
        self,
        analysis_id: str
    ):

        path = self.resolve_path(
            analysis_id
        )

        if not path.is_file():

            raise LookupError(
                "Analysis result file not found."
            )

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            result = json.load(file)

        if not isinstance(result, dict):

            raise RuntimeError(
                "Invalid stored analysis result."
            )

        return result

    # =========================================
    # DELETE ANALYSIS RESULT
    # =========================================

    def delete_result(
        self,
        analysis_id: str
    ):

        path = self.resolve_path(
            analysis_id
        )

        if not path.exists():

            return False

        path.unlink()

        return True
