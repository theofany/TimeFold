from __future__ import annotations

import os
from dataclasses import dataclass, field
import csv
from typing import Annotated, List, Optional, Set

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

from timefold.solver import SolverFactory
from timefold.solver.config import (
    Duration,
    ScoreDirectorFactoryConfig,
    SolverConfig,
    TerminationConfig,
)
from timefold.solver.domain import (
    PlanningEntityCollectionProperty,
    PlanningId,
    PlanningScore,
    PlanningVariable,
    ProblemFactCollectionProperty,
    ValueRangeProvider,
    planning_entity,
    planning_solution,
)
from timefold.solver.score import (
    Constraint,
    ConstraintCollectors,
    ConstraintFactory,
    HardSoftScore,
    Joiners,
    constraint_provider,
)


# Problem facts
@dataclass
class Day:
    id: int
    label: str
    def __repr__(self) -> str:
        return self.label


@dataclass
class HourSlot:
    hour: int  # 0-23
    def __repr__(self) -> str:
        return f"{self.hour:02d}:00"


@dataclass
class Depot:
    id: int
    name: str
    max_daily_liters: int
    open_hour: int
    close_hour: int
    required_equipment: Set[str]

    def __repr__(self) -> str:
        return f"{self.name} (max/day={self.max_daily_liters}L, {self.open_hour:02d}-{self.close_hour:02d})"


@dataclass
class Truck:
    id: int
    name: str
    capacity_liters: int
    equipment: Set[str]
    rtt_hours: float = 4.0  # round-trip time terminal-customer-terminal (hours)
    fixed_cost: int = 1
    initial_load_liters: int = 0
    priority_rank: int = 0  # smaller rank = preferred (capacity descending)

    def __repr__(self) -> str:
        return f"{self.name} ({self.capacity_liters}L, eq={sorted(self.equipment)})"


# Planning entity
@planning_entity
@dataclass
class Shipment:
    id: Annotated[int, PlanningId]
    destination: str
    quantity_liters: int
    truck: Annotated[
        Truck,
        PlanningVariable(value_range_provider_refs=["trucks"], allows_unassigned=False),
    ] = field(default=None)
    day: Annotated[
        Day,
        PlanningVariable(value_range_provider_refs=["days"], allows_unassigned=False),
    ] = field(default=None)
    slot: Annotated[
        HourSlot,
        PlanningVariable(value_range_provider_refs=["hour_slots"], allows_unassigned=False),
    ] = field(default=None)

    def __repr__(self) -> str:
        return f"{self.destination} ({self.quantity_liters}L, {self.day}, {self.slot})"


# Planning solution
@planning_solution
@dataclass
class FleetPlan:
    trucks: Annotated[
        list[Truck],
        ProblemFactCollectionProperty,
        ValueRangeProvider(id="trucks"),
    ]
    days: Annotated[
        list[Day],
        ProblemFactCollectionProperty,
        ValueRangeProvider(id="days"),
    ]
    hour_slots: Annotated[
        list[HourSlot],
        ProblemFactCollectionProperty,
        ValueRangeProvider(id="hour_slots"),
    ]
    depots: Annotated[list[Depot], ProblemFactCollectionProperty]
    shipments: Annotated[list[Shipment], PlanningEntityCollectionProperty]
    score: Annotated[HardSoftScore, PlanningScore] = field(default=None)


# Constraints
@constraint_provider
def define_constraints(factory: ConstraintFactory) -> list[Constraint]:
    return [
        truck_capacity_per_day(factory),
        depot_daily_limit(factory),
        depot_time_window(factory),
        arrival_time_window(factory),
        equipment_requirement(factory),
        prefer_truck_priority(factory),
        truck_usage_cost(factory),
        unused_capacity_per_day(factory),
        prefer_earlier_day(factory),
    ]


def truck_capacity_per_day(factory: ConstraintFactory) -> Constraint:
    return (
        factory.for_each(Shipment)
        .filter(lambda s: s.truck is not None and s.day is not None)
        .group_by(
            lambda s: (s.truck, s.day),
            ConstraintCollectors.sum(lambda s: s.quantity_liters),
        )
        .filter(lambda td, total: total + td[0].initial_load_liters > td[0].capacity_liters)
        .penalize(
            HardSoftScore.ONE_HARD,
            lambda td, total: total + td[0].initial_load_liters - td[0].capacity_liters,
        )
        .as_constraint("Truck capacity per day")
    )


def depot_daily_limit(factory: ConstraintFactory) -> Constraint:
    return (
        factory.for_each(Depot)
        .join(Shipment, Joiners.equal(lambda d: d.name, lambda s: s.destination))
        .filter(lambda d, s: s.day is not None)
        .group_by(
            lambda d, s: (d, s.day),
            ConstraintCollectors.sum(lambda d, s: s.quantity_liters),
        )
        .filter(lambda dd, total: total > dd[0].max_daily_liters)
        .penalize(
            HardSoftScore.ONE_HARD,
            lambda dd, total: total - dd[0].max_daily_liters,
        )
        .as_constraint("Depot daily limit")
    )


def depot_time_window(factory: ConstraintFactory) -> Constraint:
    # Planstart (slot.hour) must be within depot open/close hours (inclusive).
    return (
        factory.for_each(Depot)
        .join(Shipment, Joiners.equal(lambda d: d.name, lambda s: s.destination))
        .filter(lambda d, s: s.slot is not None)
        .filter(lambda d, s: not (d.open_hour <= s.slot.hour <= d.close_hour))
        .penalize(HardSoftScore.ONE_HARD, lambda d, s: 1)
        .as_constraint("Depot time window")
    )


def arrival_time_window(factory: ConstraintFactory) -> Constraint:
    # arrival_time = planstart + (rtt_hours - 1) / 2 must be within open/close.
    return (
        factory.for_each(Depot)
        .join(Shipment, Joiners.equal(lambda d: d.name, lambda s: s.destination))
        .filter(lambda d, s: s.slot is not None and s.truck is not None)
        .filter(
            lambda d, s: not (
                d.open_hour
                <= s.slot.hour + max((s.truck.rtt_hours - 1.0) / 2.0, 0.0)
                <= d.close_hour
            )
        )
        .penalize(HardSoftScore.ONE_HARD, lambda d, s: 1)
        .as_constraint("Arrival time window")
    )


def equipment_requirement(factory: ConstraintFactory) -> Constraint:
    # Truck must satisfy depot required equipment.
    return (
        factory.for_each(Depot)
        .join(Shipment, Joiners.equal(lambda d: d.name, lambda s: s.destination))
        .filter(lambda d, s: s.truck is not None)
        .filter(lambda d, s: not d.required_equipment.issubset(s.truck.equipment))
        .penalize(HardSoftScore.ONE_HARD, lambda d, s: 1)
        .as_constraint("Equipment requirement")
    )


def prefer_truck_priority(factory: ConstraintFactory) -> Constraint:
    # Softly penalize using lower-priority (smaller) trucks. Lower rank = better.
    return (
        factory.for_each(Shipment)
        .filter(lambda s: s.truck is not None)
        .penalize(
            HardSoftScore.of_soft(50),
            lambda s: s.truck.priority_rank,
        )
        .as_constraint("Prefer larger trucks")
    )


def truck_usage_cost(factory: ConstraintFactory) -> Constraint:
    # Penalti lembut jika truk dipakai.
    return (
        factory.for_each(Truck)
        .if_exists(Shipment, Joiners.equal(lambda t: t, lambda s: s.truck))
        .penalize(HardSoftScore.of_soft(10), lambda truck: truck.fixed_cost)
        .as_constraint("Truck usage cost")
    )


def unused_capacity_per_day(factory: ConstraintFactory) -> Constraint:
    # Penalti lembut untuk ruang kosong per truk per hari.
    return (
        factory.for_each(Shipment)
        .filter(lambda s: s.truck is not None and s.day is not None)
        .group_by(
            lambda s: (s.truck, s.day),
            ConstraintCollectors.sum(lambda s: s.quantity_liters),
        )
        .penalize(
            HardSoftScore.of_soft(1),
            lambda td, total: max(
                0, td[0].capacity_liters - td[0].initial_load_liters - total
            ),
        )
        .as_constraint("Unused capacity per day")
    )


def prefer_earlier_day(factory: ConstraintFactory) -> Constraint:
    return (
        factory.for_each(Shipment)
        .filter(lambda s: s.day is not None)
        .penalize(
            HardSoftScore.of_soft(5),
            lambda s: max(0, s.day.id - 1),
        )
        .as_constraint("Prefer earlier day")
    )


# Data loading
def generate_default_problem() -> FleetPlan:
    days = [Day(id=1, label="Day 1"), Day(id=2, label="Day 2")]
    hour_slots = [HourSlot(hour=h) for h in range(6, 18)]
    depots = [
        Depot(id=1, name="Depot A", max_daily_liters=2500, open_hour=7, close_hour=15, required_equipment={"pump"}),
        Depot(id=2, name="Depot B", max_daily_liters=2200, open_hour=8, close_hour=16, required_equipment={"pump", "meter"}),
        Depot(id=3, name="Depot C", max_daily_liters=2000, open_hour=6, close_hour=18, required_equipment={"meter"}),
    ]
    trucks = [
        Truck(id=1, name="Titan", capacity_liters=32000, equipment={"pump", "meter"}, fixed_cost=5, priority_rank=0, rtt_hours=6.0),
        Truck(id=2, name="Goliath", capacity_liters=24000, equipment={"pump"}, fixed_cost=4, priority_rank=1, rtt_hours=5.5),
        Truck(id=3, name="Colossus", capacity_liters=16000, equipment={"pump", "meter"}, fixed_cost=3, priority_rank=2, rtt_hours=5.0),
        Truck(id=4, name="Ranger", capacity_liters=10000, equipment={"pump"}, fixed_cost=2, priority_rank=3, rtt_hours=4.0),
        Truck(id=5, name="Falcon", capacity_liters=8000, equipment={"meter"}, fixed_cost=2, priority_rank=4, rtt_hours=3.5),
        Truck(id=6, name="Swift", capacity_liters=5000, equipment={"pump"}, fixed_cost=1, priority_rank=5, rtt_hours=3.0),
    ]
    # Pre-assign truck/day/slot just to populate fields; solver will reassign.
    shipments = [
        Shipment(id=1, destination="Depot A", quantity_liters=18000, day=days[0], truck=trucks[0], slot=hour_slots[0]),
        Shipment(id=2, destination="Depot A", quantity_liters=5000, day=days[0], truck=trucks[1], slot=hour_slots[1]),
        Shipment(id=3, destination="Depot B", quantity_liters=7000, day=days[0], truck=trucks[2], slot=hour_slots[2]),
        Shipment(id=4, destination="Depot B", quantity_liters=9000, day=days[0], truck=trucks[3], slot=hour_slots[3]),
        Shipment(id=5, destination="Depot C", quantity_liters=6000, day=days[0], truck=trucks[4], slot=hour_slots[4]),
        Shipment(id=6, destination="Depot C", quantity_liters=4000, day=days[0], truck=trucks[5], slot=hour_slots[5]),
    ]
    return FleetPlan(trucks=trucks, days=days, hour_slots=hour_slots, depots=depots, shipments=shipments)


def load_problem_from_yaml(path: str = "config.yaml") -> FleetPlan:
    if yaml is None:
        raise ImportError("PyYAML tidak terpasang. Jalankan: pip install pyyaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"config tidak ditemukan: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    days_data = data.get("days", [])
    depots_data = data.get("depots", [])
    trucks_data = data.get("trucks", [])
    shipments_data = data.get("shipments", [])
    allowed_hours = data.get("allowed_hours")
    if allowed_hours:
        hour_slots = [HourSlot(hour=int(h)) for h in allowed_hours]
    else:
        hour_slots = [HourSlot(hour=h) for h in range(0, 24)]

    days: list[Day] = [Day(id=int(d["id"]), label=str(d.get("label", f"Day {d['id']}"))) for d in days_data]
    if not days:
        days = [Day(id=1, label="Day 1")]

    depots: list[Depot] = []
    for d in depots_data:
        required_equipment = set(map(str, d.get("required_equipment", [])))
        depots.append(
            Depot(
                id=int(d["id"]),
                name=str(d["name"]),
                max_daily_liters=int(d["max_daily_liters"]),
                open_hour=int(d.get("open_hour", 0)),
                close_hour=int(d.get("close_hour", 23)),
                required_equipment=required_equipment,
            )
        )
    depot_by_name = {d.name: d for d in depots}

    # establish priority rank based on descending capacity
    capacities_sorted = sorted({int(t["capacity_liters"]) for t in trucks_data}, reverse=True)
    capacity_to_rank = {cap: idx for idx, cap in enumerate(capacities_sorted)}

    trucks: list[Truck] = []
    for t in trucks_data:
        cap = int(t["capacity_liters"])
        trucks.append(
            Truck(
                id=int(t["id"]),
                name=str(t["name"]),
                capacity_liters=cap,
                equipment=set(map(str, t.get("equipment", []))),
                initial_load_liters=int(t.get("initial_load_liters", 0)),
                fixed_cost=int(t.get("fixed_cost", 1)),
                priority_rank=capacity_to_rank.get(cap, len(capacity_to_rank)),
                rtt_hours=float(t.get("rtt_hours", 4.0)),
            )
        )

    # If depot missing, create with generous defaults.
    def get_or_create_depot(dest: str) -> Depot:
        if dest in depot_by_name:
            return depot_by_name[dest]
        new = Depot(id=len(depot_by_name) + 1000, name=dest, max_daily_liters=10**9, open_hour=0, close_hour=23, required_equipment=set())
        depot_by_name[dest] = new
        return new

    shipments: list[Shipment] = []
    first_day = days[0]
    first_slot = hour_slots[0]
    for s in shipments_data:
        dest = str(s["destination"])
        depot = get_or_create_depot(dest)
        shipments.append(
            Shipment(
                id=int(s["id"]),
                destination=dest,
                quantity_liters=int(s["quantity_liters"]),
                day=first_day,
                slot=first_slot,
            )
        )

    depots = list(depot_by_name.values())
    return FleetPlan(trucks=trucks, days=days, hour_slots=hour_slots, depots=depots, shipments=shipments)


# Solver runner
def solve() -> FleetPlan:
    try:
        problem = load_problem_from_yaml()
    except Exception as exc:
        print(f"[info] Gagal baca config.yaml, pakai data default. Detail: {exc}")
        problem = generate_default_problem()

    solver_config = SolverConfig(
        solution_class=FleetPlan,
        entity_class_list=[Shipment],
        score_director_factory_config=ScoreDirectorFactoryConfig(
            constraint_provider_function=define_constraints
        ),
        termination_config=TerminationConfig(spent_limit=Duration(seconds=5)),
    )

    solver = SolverFactory.create(solver_config).build_solver()
    return solver.solve(problem)


# Pretty printer
def print_solution(solution: FleetPlan) -> None:
    print(f"Score: {solution.score}")
    for day in solution.days:
        print(f"[{day.label}]")
        per_truck: dict[int, list[Shipment]] = {t.id: [] for t in solution.trucks}
        for s in solution.shipments:
            if s.day == day and s.truck is not None:
                per_truck[s.truck.id].append(s)

        for truck in solution.trucks:
            cargo = per_truck[truck.id]
            total_shipments = sum(s.quantity_liters for s in cargo)
            total_with_initial = total_shipments + truck.initial_load_liters
            print(
                f"  - {truck.name} | cap {truck.capacity_liters}L | load {total_with_initial}/{truck.capacity_liters} L "
                f"(shipments={total_shipments}, init={truck.initial_load_liters}) eq={sorted(truck.equipment)}"
            )
            for s in cargo:
                print(f"      -> {s.destination}: {s.quantity_liters} L @ {s.slot}")
        print("")


def write_solution_csv(solution: FleetPlan, path: str = "solution.csv") -> None:
    rows: list[dict[str, str]] = []
    for s in solution.shipments:
        if s.truck is None or s.day is None or s.slot is None:
            continue
        arrival = s.slot.hour + max((s.truck.rtt_hours - 1.0) / 2.0, 0.0)
        rows.append(
            {
                "day": s.day.label,
                "destination": s.destination,
                "quantity_liters": str(s.quantity_liters),
                "truck": s.truck.name,
                "truck_capacity": str(s.truck.capacity_liters),
                "slot_hour": str(s.slot.hour),
                "arrival_hour_est": f"{arrival:.2f}",
                "rtt_hours": f"{s.truck.rtt_hours:.2f}",
                "equipment": ",".join(sorted(s.truck.equipment)),
            }
        )

    fieldnames = [
        "day",
        "destination",
        "quantity_liters",
        "truck",
        "truck_capacity",
        "slot_hour",
        "arrival_hour_est",
        "rtt_hours",
        "equipment",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    best_solution = solve()
    print_solution(best_solution)
    write_solution_csv(best_solution)
