import time

class Timeout(Exception):
    '''Simple exception to be able to end a search across all depths instantly.'''
    pass

def calculate_deadline(timeout_seconds: float):
    '''Get the time when Timeout should be triggered.'''
    return time.perf_counter() + timeout_seconds

def check_time(deadline: float, safety_buffer: float):
    '''Check if we passed the safe time to run the search.'''
    if time.perf_counter() >= deadline - safety_buffer:
        raise Timeout()
    