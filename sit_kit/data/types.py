from enum import Enum
from collections import namedtuple


class SITVersion(Enum):
    PC_ADULT = 1
    ONLINE_ADULT = 2
    ONLINE_KIDS_1 = 3
    ONLINE_KIDS_2 = 4
    ONLINE_ED = 5  # Eating disorder
    ONLINE_ADULT_2_PARTS = 6


class SITCondition(Enum):
    ASD = 1  # Autistic
    MDD = 2  # Depression
    ADHD = 3
    SAD = 4  # Social Anxiety
    HG = 5  # Control group
    MULT = 6  # Multiclass label: ASD, INT, MIX (ASD + INT), CON (Control group)
    OTHER = 7  # containing other conditions, e.g., PTSD

Part = namedtuple('Part', ['name', 'speaker', 'start', 'end'])

SIT_PARTS = {
    SITVersion.ONLINE_ADULT: {
        '1': [
            Part(name='neutral', speaker='actress', start=None, end=None),
        ],
        '2': [
            Part(name='neutral', speaker='actress', start=None, end=16),
            Part(name='neutral', speaker='participant', start=16, end=None),
        ],
        '3': [
            Part(name='joy', speaker='actress', start=None, end=None),
        ],
        '4': [
            Part(name='joy', speaker='actress', start=None, end=6),
            Part(name='joy', speaker='participant', start=6, end=None),
        ],
        '5': [
            Part(name='disgust', speaker='actress', start=None, end=None),
        ],
        '6': [
            Part(name='disgust', speaker='actress', start=None, end=6),
            Part(name='disgust', speaker='participant', start=6, end=None),
        ],
    },
    SITVersion.ONLINE_ADULT_2_PARTS: {
        '1': [
            Part(name='neutral', speaker='actress', start=None, end=40),
            Part(name='neutral', speaker='participant', start=40, end=66),
            Part(name='joy', speaker='actress', start=66, end=97),
            Part(name='joy', speaker='participant', start=97, end=123),
            Part(name='disgust', speaker='actress', start=123, end=156),
            Part(name='disgust', speaker='participant', start=156, end=None),
        ]
    },
    SITVersion.PC_ADULT: {
        '2': [
            Part(name='neutral', speaker='actress', start=None, end=40),
            Part(name='neutral', speaker='participant', start=40, end=66),
            Part(name='joy', speaker='actress', start=66, end=97),
            Part(name='joy', speaker='participant', start=97, end=123),
            Part(name='disgust', speaker='actress', start=123, end=156),
            Part(name='disgust', speaker='participant', start=156, end=None),
        ]
    },
    SITVersion.ONLINE_ED: {
        '1': [
            Part(name='neutral', speaker='actress', start=None, end=39),
            Part(name='neutral', speaker='participant', start=39, end=68),
            Part(name='joy', speaker='actress', start=68, end=94),
            Part(name='joy', speaker='participant', start=94, end=125),
            Part(name='disgust', speaker='actress', start=125, end=158),
            Part(name='disgust', speaker='participant', start=158, end=189),
            # Part(name='outro', speaker='actress', start=189, end=None),
        ]
    },
    SITVersion.ONLINE_KIDS_1: {
        '0': [
            Part(name='neutral', speaker='actress', start=None, end=27),
            Part(name='picture', speaker='actress', start=27, end=42),
            Part(name='neutral', speaker='actress', start=42, end=None),
        ],
        '1': [
            Part(name='picture', speaker='participant', start=None, end=None),
        ],
        '2': [
            Part(name='neutral', speaker='actress', start=None, end=None),
        ],
        '3': [
            Part(name='joy', speaker='actress', start=None, end=None),
        ],
        '4': [
            Part(name='joy', speaker='participant', start=None, end=None),
        ],
        '5': [
            Part(name='disgust', speaker='actress', start=None, end=None),
        ],
        '6': [
            Part(name='disgust', speaker='participant', start=None, end=None),
        ],
        '7': [
            Part(name='neutral', speaker='actress', start=None, end=None),
        ],
        '8': [
            Part(name='debriefing', speaker='actress', start=None, end=None),
        ],
    },
}
