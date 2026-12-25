def format_time(seconds: float) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours}h {minutes}m {seconds:.2f}s"
    if minutes:
        return f"{minutes}m {seconds:.2f}s"
    return f"{seconds:.2f}s"
