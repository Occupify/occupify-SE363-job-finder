#!/usr/bin/env python3
"""[Crawler Scheduler] Automated daily crawl scheduler for Occupify.

Supports:
- Daily execution at a specified local time (e.g., 08:00)
- Configurable interval in hours (e.g., every 24 hours)
- Graceful shutdown on SIGINT/SIGTERM
- Immediate run-on-startup flag (--run-now)
- Comprehensive logging and error recovery between scheduled runs
"""

import datetime
import logging
import signal
import threading
import time
from typing import Callable, Optional

from crawler.config import CRAWLER_SCHEDULE_TIME

logger = logging.getLogger(__name__)


class DailyCrawlerScheduler:
    """Manages scheduled daily execution of the Occupify crawl pipeline."""

    def __init__(
        self,
        crawl_fn: Callable[[], None],
        run_time: str = CRAWLER_SCHEDULE_TIME,
        interval_hours: Optional[float] = None,
        run_now: bool = False,
    ):
        """
        Args:
            crawl_fn: Callable executing the crawl job.
            run_time: HH:MM 24-hour string for daily execution (default: CRAWLER_SCHEDULE_TIME).
            interval_hours: If set, overrides run_time to run every N hours.
            run_now: Whether to trigger an immediate crawl before entering schedule loop.
        """
        if interval_hours is not None and interval_hours <= 0:
            raise ValueError("interval_hours must be positive")
        self.crawl_fn = crawl_fn
        self.run_time_str = run_time
        self.interval_hours = interval_hours
        self.run_now = run_now
        self.running = False
        self.stop_event = threading.Event()
        self._target_hour, self._target_minute = self._parse_time(run_time)

    def stop(self) -> None:
        """Signals the scheduler and any active crawl to stop gracefully."""
        self.running = False
        self.stop_event.set()

    @staticmethod
    def _parse_time(time_str: str) -> tuple[int, int]:
        """Parses 'HH:MM' string into (hour, minute)."""
        try:
            parts = time_str.strip().split(":")
            hour = int(parts[0])
            minute = int(parts[1]) if len(parts) > 1 else 0
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError("Hour must be 0-23, minute 0-59")
            return hour, minute
        except Exception as e:
            logger.warning("Invalid time format '%s' (%s), defaulting to 08:00", time_str, e)
            return 8, 0

    def calculate_next_run(self, now: Optional[datetime.datetime] = None) -> datetime.datetime:
        """Calculates the next datetime when the crawl should trigger."""
        current = now or datetime.datetime.now()
        if self.interval_hours is not None:
            return current + datetime.timedelta(hours=self.interval_hours)

        candidate = current.replace(
            hour=self._target_hour,
            minute=self._target_minute,
            second=0,
            microsecond=0,
        )
        if candidate <= current:
            candidate += datetime.timedelta(days=1)
        return candidate

    def run_once(self) -> bool:
        """Executes a single crawl cycle with error isolation."""
        logger.info("event=scheduler_cycle_started run_time=%s", self.run_time_str)
        start_ts = time.time()
        try:
            self.crawl_fn()
            elapsed = time.time() - start_ts
            logger.info("event=scheduler_cycle_completed duration_s=%.2f", elapsed)
            return True
        except Exception as exc:
            elapsed = time.time() - start_ts
            logger.error(
                "event=scheduler_cycle_failed duration_s=%.2f error=%s",
                elapsed,
                exc,
                exc_info=True,
            )
            return False

    def start(self, max_cycles: Optional[int] = None) -> None:
        """Starts the scheduler loop. Blocks until stopped or max_cycles reached."""
        self.stop_event.clear()
        self.running = True

        def _handle_exit(sig, frame):
            logger.info("event=scheduler_signal_received signal=%s action=graceful_stop", sig)
            self.stop()

        installed_handlers = False
        prev_sigint = None
        prev_sigterm = None
        if threading.current_thread() is threading.main_thread():
            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_exit)
            signal.signal(signal.SIGTERM, _handle_exit)
            installed_handlers = True

        cycle_count = 0
        try:
            if self.run_now and self.running and not self.stop_event.is_set():
                logger.info("event=scheduler_run_now_triggered")
                self.run_once()
                cycle_count += 1
                if max_cycles is not None and cycle_count >= max_cycles:
                    logger.info("event=scheduler_max_cycles_reached max_cycles=%d", max_cycles)
                    self.running = False
                    return

            while self.running and not self.stop_event.is_set():
                next_run = self.calculate_next_run()
                seconds_to_wait = (next_run - datetime.datetime.now()).total_seconds()

                logger.info(
                    "event=scheduler_waiting next_run=%s wait_seconds=%d",
                    next_run.strftime("%Y-%m-%d %H:%M:%S"),
                    int(max(0, seconds_to_wait)),
                )

                # Wait in responsive slices using stop_event so SIGINT/SIGTERM wakes immediately
                while self.running and not self.stop_event.is_set() and seconds_to_wait > 0:
                    sleep_chunk = min(seconds_to_wait, 5.0)
                    if self.stop_event.wait(timeout=sleep_chunk):
                        break
                    seconds_to_wait = (next_run - datetime.datetime.now()).total_seconds()

                if not self.running or self.stop_event.is_set():
                    break

                self.run_once()
                cycle_count += 1
                if max_cycles is not None and cycle_count >= max_cycles:
                    logger.info("event=scheduler_max_cycles_reached max_cycles=%d", max_cycles)
                    self.running = False
                    break
        finally:
            if installed_handlers:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            logger.info("event=scheduler_stopped cycles_completed=%d", cycle_count)
