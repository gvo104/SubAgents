"""Снимок входных данных и настроек без секретов."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import config


def save_run_metadata(run_dir, question, data_file):
    file = Path(data_file)
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    source = next((v for k, v in config.DATASET_METADATA.items() if Path(k).resolve() == file.resolve()), {})
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'question': question,
                'input': {'path': str(file.resolve()), 'sha256': digest.hexdigest(),
                          'source': source.get('source'), 'downloaded_at': source.get('downloaded_at')},
                'settings': {'llm_provider': config.LLM_PROVIDER, 'model': config.LLM_MODELS[config.LLM_PROVIDER],
                             'temperature': config.LLM_TEMPERATURE, 'max_tokens': config.LLM_MAX_TOKENS,
                             'timeout_seconds': config.LLM_TIMEOUT_SECONDS, 'agent_limits': config.AGENT_LIMITS,
                             'search_provider': config.WEB_SEARCH_PROVIDER}}
    path = Path(run_dir) / 'manifest.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return path
