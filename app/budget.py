"""The budget guard: keeps each team's monthly AI spending under its limit.

Before an AI call, the gateway checks how much the team has spent this month:
- under warn_at (e.g. 80%) of its budget: nothing changes;
- at or above warn_at: the reply carries a warning header;
- at or above 100%: the team's on_exceed rule applies, either "downgrade"
  (switch to the cheap model) or "block" (refuse the call).

Cached answers cost nothing, so they are served even after a budget runs out.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

Action = Literal["allow", "warn", "downgrade", "block"]


class TeamBudget(BaseModel):
    monthly_usd: float
    on_exceed: Literal["downgrade", "block"]


class BudgetConfig(BaseModel):
    warn_at: float
    default: TeamBudget
    teams: dict[str, TeamBudget]

    def for_team(self, team: str) -> TeamBudget:
        return self.teams.get(team, self.default)


@lru_cache
def load_budgets(path: Path) -> BudgetConfig:
    return BudgetConfig(**yaml.safe_load(path.read_text()))


@dataclass
class BudgetStatus:
    team: str
    limit_usd: float
    spent_usd: float
    action: Action
    on_exceed: str

    @property
    def remaining_usd(self) -> float:
        return max(self.limit_usd - self.spent_usd, 0.0)

    @property
    def used_ratio(self) -> float:
        return self.spent_usd / self.limit_usd if self.limit_usd else 1.0


def decide(team: str, spent_usd: float, config: BudgetConfig) -> BudgetStatus:
    """What to do with this team's next AI call, given what it has spent this month."""
    budget = config.for_team(team)
    used = spent_usd / budget.monthly_usd if budget.monthly_usd else 1.0
    if used >= 1.0:
        action: Action = budget.on_exceed
    elif used >= config.warn_at:
        action = "warn"
    else:
        action = "allow"
    return BudgetStatus(team, budget.monthly_usd, spent_usd, action, budget.on_exceed)
