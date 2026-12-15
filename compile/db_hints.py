"""Database-level constants mined from the expert pipelines.

`hand_written.py` filters satscores with rtype == 'S' in 9 of the
california_schools pipelines; only those rows carry valid SAT scores. We expose
this as a prompt hint (the automatic planner cannot guess it from the schema).
"""

DB_HINTS = {
    "california_schools": (
        "satscores rows are valid SAT-score rows only when rtype = 'S'; "
        "always add this filter when using satscores."
    ),
    "european_football_2": (
        "Player.weight is stored in pounds (lbs) and Player.height in cm. "
        "Questions may state kilograms: convert (1 kg = 2.20462 lbs)."
    ),
}
