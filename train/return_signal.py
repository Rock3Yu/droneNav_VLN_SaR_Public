from dataclasses import dataclass


@dataclass
class ReturnTrigger:
    reason: str  # "stop" / "timeout"
    step: int


class ReturnSignal:
    def __init__(self, max_steps: int = 100, return_reserve: int = 30):
        self.max_steps = max_steps
        self.return_reserve = return_reserve

    def check(self, step: int, action: int, pos: list = None) -> ReturnTrigger | None:
        if action == 0:
            return ReturnTrigger(reason="stop", step=step)
        if step >= self.max_steps - self.return_reserve:
            return ReturnTrigger(reason="timeout", step=step)
        return None
