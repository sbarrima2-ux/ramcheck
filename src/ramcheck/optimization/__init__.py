"""Safe, reversible hardware optimization engine."""

from ramcheck.optimization.optimizer import (
    OptimizationAction,
    OptimizationPlan,
    OptimizationProfile,
    adjust_plan_for_ram_change,
    execute_approved_unload,
    generate_optimization_plan,
)

__all__ = [
    "OptimizationAction",
    "OptimizationPlan",
    "OptimizationProfile",
    "adjust_plan_for_ram_change",
    "execute_approved_unload",
    "generate_optimization_plan",
]
