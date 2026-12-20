"""Source and normalized clips share the loader's filename convention."""


def clip_key(pattern, stem):
    match = pattern.match(stem)
    if match is None:
        return None
    return match.group("id").strip(), match.group("clip")
