"""Guided collection phases used by the personal EmotiBit pilot."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Phase:
    label: str
    title: str
    seconds: int
    instructions: str


REST = Phase("REST", "Seated baseline", 180,
             "Sit quietly with your sensor wrist supported. Keep it still and breathe normally.")
RECOVERY = Phase("RECOVERY", "Seated recovery", 300,
                 "Put your wrist back in the baseline position and sit quietly.")
SUBTRACTION = Phase("STRESS_TASK", "Serial subtraction", 120,
                    "Start at 1022. Subtract 13 repeatedly and say each result aloud. "
                    "The first result is 1009. Keep going from the previous result.")
STROOP = Phase("STRESS_TASK", "Stroop colour-word task", 120,
               "Say the ink colour of each word shown below. A new word appears every two seconds.")
EXERCISE = Phase("EXERCISE", "Steady exercise", 180,
                 "Walk or pedal a stationary bike at a comfortable, steady pace. "
                 "Begin moving when this phase starts.")
EXERCISE_RECOVERY = Phase("RECOVERY", "Exercise recovery", 120,
                          "Stop the activity and sit quietly. Keep the sensor on.")

PROTOCOLS = {
    "Mental arithmetic": ("subtraction", (REST, SUBTRACTION, RECOVERY)),
    "Stroop": ("stroop", (REST, STROOP, RECOVERY)),
    "Exercise": ("exercise", (REST, EXERCISE, EXERCISE_RECOVERY)),
}

# (word, ink colour): a repeating set of incongruent stimuli for the pilot.
STROOP_CARDS = (
    ("BLUE", "#bd201e"), ("GREEN", "#1a52bd"), ("RED", "#7643a3"),
    ("PURPLE", "#187840"), ("GREEN", "#bd201e"), ("BLUE", "#7643a3"),
    ("RED", "#187840"), ("PURPLE", "#1a52bd"),
)
