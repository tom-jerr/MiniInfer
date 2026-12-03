"""Keep failure diagnostics without retaining frames that own device resources."""

import traceback


def release_exception_frames(error: BaseException) -> str:
  diagnostic = "".join(traceback.format_exception(error))
  errors, seen = [error], set()
  while errors:
    current = errors.pop()
    if current is None or id(current) in seen:
      continue
    seen.add(id(current))
    current.__traceback__ = None
    errors.extend((current.__cause__, current.__context__))
  return diagnostic
