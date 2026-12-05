"""Guided collection phases used by the personal EmotiBit pilot."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Phase:
    label: str
    title: str
    seconds: int
    instructions: str


REST = Phase("REST", "Sit and rest", 180,
             "Rest your arm on the table. Stay still and breathe normally.")
RECOVERY = Phase("RECOVERY", "Sit and rest again", 300,
                 "Rest your arm on the table again. Stay still and breathe normally.")
SUBTRACTION = Phase("STRESS_TASK", "Count backwards", 120,
                    "Start at 1022. Subtract 13 and say the answer out loud. Keep subtracting 13 until the timer ends.")
STROOP = Phase("STRESS_TASK", "Name the ink colour", 120,
               "Say the colour you see. A new word appears every two seconds.")
EXERCISE = Phase("EXERCISE", "Walk or pedal", 180,
                 "Walk or pedal a stationary bike at a comfortable, steady pace until the timer ends.")
EXERCISE_RECOVERY = Phase("RECOVERY", "Sit and rest again", 120,
                          "Stop moving and sit down. Keep the sensor on.")

QUICK_TEST = "5-minute demo"

PROTOCOLS = {
    "Mental arithmetic": ("subtraction", (REST, SUBTRACTION, RECOVERY)),
    "Stroop": ("stroop", (REST, STROOP, RECOVERY)),
    "Exercise": ("exercise", (REST, EXERCISE, EXERCISE_RECOVERY)),
    QUICK_TEST: ("quick", (
        replace(REST, seconds=90), replace(SUBTRACTION, seconds=60),
        replace(EXERCISE, seconds=60), replace(EXERCISE_RECOVERY, seconds=90),
    )),
}

# (word, ink colour): a repeating set of incongruent stimuli for the pilot.
STROOP_CARDS = (
    ("BLUE", "#bd201e"), ("GREEN", "#1a52bd"), ("RED", "#7643a3"),
    ("PURPLE", "#187840"), ("GREEN", "#bd201e"), ("BLUE", "#7643a3"),
    ("RED", "#187840"), ("PURPLE", "#1a52bd"),
)
