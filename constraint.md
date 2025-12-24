# Constraints in schedule.py

Hard constraints

- Truck capacity per day: total liters per truck+day (shipments + initial load) must not exceed truck capacity.
- Depot daily limit: total liters delivered to a depot per day must not exceed its max_daily_liters.
- Depot time window: planstart (hour_slot) must fall within depot open_hour..close_hour (inclusive).
- Arrival time window: arrival = planstart + (rtt_hours - 1)/2 must also be within depot open_hour..close_hour.
- Equipment requirement: truck must have all required_equipment specified by the depot.

Soft constraints

- Prefer larger trucks: penalize using lower-priority (smaller capacity) trucks (priority_rank).
- Truck usage cost: penalize each truck that is used at least once.
- Unused capacity per day: penalize remaining capacity per truck per day.
- Prefer earlier day: penalize assigning shipments to later days.
