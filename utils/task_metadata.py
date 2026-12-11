"""Normalize metadata when importing navigation tasks and archived episode records."""
import re

_DIGEST = re.compile(r'(?:[0-9a-f]{32}|[0-9a-f]{40}|[0-9a-f]{64}|[0-9a-f]{128})', re.I)
_PRIVATE = re.compile(r'(?:^|_)(?:sha(?:1|256|512)|md5|hash(?:es)?|checksums?|digest)(?:_|$)', re.I)


_CHINESE = re.compile(r'[\u3400-\u9fff]')
_LOCALIZED = {'instruction_zh', 'description_zh'}


def published_sampling_namespace(task_id):
    """Keep release labels used by the original random seeds out of the task files."""
    match = re.fullmatch(r'scene_[0-9]{3}_(IF|OBJNAV|MULTIOBJNAV|POINTNAV)_[0-9]{3}', task_id or '')
    if match:
        return 'pointnav_random_esdf125_v1' if match[1] == 'POINTNAV' else 'v2_grounded'
    return None


def public_metadata(value):
    if isinstance(value, dict):
        return {key: public_metadata(item) for key, item in value.items()
                if key not in _LOCALIZED and key not in ('source_generation_signature', 'layout_signature')
                and not (key in ('instruction_clause', 'previous_instruction_clause')
                         and isinstance(item, str) and _CHINESE.search(item))
                and not (isinstance(key, str) and _PRIVATE.search(key))
                and not (isinstance(item, str) and _DIGEST.fullmatch(item))}
    if isinstance(value, (list, tuple)):
        return [public_metadata(item) for item in value
                if not (isinstance(item, dict) and isinstance(item.get("field"), str)
                        and item["field"].rsplit(".", 1)[-1] in _LOCALIZED)]
    return value
