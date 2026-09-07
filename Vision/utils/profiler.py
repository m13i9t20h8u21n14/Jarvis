import time
import collections

class Profiler:
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.metrics = collections.defaultdict(lambda: collections.deque(maxlen=window_size))
        self.timers = {}
        self.fps_timers = {}

    def start_timer(self, name):
        self.timers[name] = time.time()

    def stop_timer(self, name):
        if name in self.timers:
            latency = (time.time() - self.timers[name]) * 1000.0  # to ms
            self.metrics[f"{name}_latency"].append(latency)
            del self.timers[name]

    def tick(self, name):
        current_time = time.time()
        if name in self.fps_timers:
            elapsed = current_time - self.fps_timers[name]
            if elapsed > 0:
                self.metrics[f"{name}_fps"].append(1.0 / elapsed)
        self.fps_timers[name] = current_time

    def get_avg(self, metric_name):
        q = self.metrics.get(metric_name)
        if not q or len(q) == 0:
            return 0.0
        return sum(q) / len(q)

    def get_all_metrics(self):
        result = {}
        for k in self.metrics.keys():
            result[k] = self.get_avg(k)
        return result
