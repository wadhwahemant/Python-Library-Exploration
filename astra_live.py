import cv2
import numpy as np
import math
import time
from pathlib import Path
from dataclasses import dataclass


# ==========================================
# CONFIGURATION
# ==========================================

GROW = 3.5
REVEAL = 1.5
SKY_WAIT = 2.0
BURST = 2.4
LOST = 0.85

CLOSE = 0.36
OPEN = 0.57

GOLD = (35, 169, 255)
LIGHT = (185, 239, 255)


# ==========================================
# MATHEMATICAL FUNCTIONS
# ==========================================

def clamp(x):
    return float(np.clip(x, 0, 1))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def pt(p):
    return tuple(np.rint(p).astype(int))


def mix(a, b, alpha):
    return cv2.addWeighted(
        a, 1 - alpha,
        b, alpha,
        0
    )


def tint(frame, color, alpha):

    a = np.asarray(
        alpha, np.float32
    )[..., None]

    return np.clip(
        frame * (1 - a)
        + np.asarray(color) * a,
        0,
        255
    ).astype(np.uint8)


def line(img, points, color, thickness=1):

    cv2.polylines(
        img,
        [np.rint(points).astype(np.int32)],
        False,
        color,
        max(1, int(thickness)),
        cv2.LINE_AA
    )


def curve(a, b, c, d):

    t = np.linspace(0, 1, 40)[:, None]

    a, b, c, d = map(
        np.array, (a, b, c, d)
    )

    return (
        (1 - t)**3 * a
        + 3 * (1 - t)**2 * t * b
        + 3 * (1 - t) * t*t * c
        + t**3 * d
    )


# ==========================================
# INDIVIDUAL HAND TRACKING
# ==========================================

@dataclass
class Hand:

    label: str
    palm: np.ndarray
    pinch_point: np.ndarray
    ratio: float
    points: np.ndarray


def parse_hands(result, w, h):

    hands = []

    for i, landmarks in enumerate(
        result.hand_landmarks
    ):

        p = np.array(
            [(v.x*w, v.y*h) for v in landmarks],
            np.float32
        )

        label = ""

        if (
            i < len(result.handedness)
            and result.handedness[i]
        ):

            label = (
                result.handedness[i][0]
                .category_name or ""
            )

        palm = p[[0, 5, 9, 13, 17]].mean(0)

        size = max(
            10.,
            np.linalg.norm(p[0] - p[9]),
            np.linalg.norm(p[5] - p[17])
        )

        pinch_point = (p[4] + p[8]) / 2

        ratio = float(
            np.linalg.norm(p[4] - p[8]) / size
        )

        hands.append(
            Hand(
                label,
                palm,
                pinch_point,
                ratio,
                p
            )
        )

    return hands


# ==========================================
# ANIMATION STATE MACHINE
# ==========================================

class Sequence:

    def __init__(self, w, h):

        self.w = w
        self.h = h

        # Maximum size stays constant.

        self.span = min(
            w * 0.72,
            h * 0.90
        )

        self.grip = np.array([
            w * 0.5,
            h * 0.32
        ])

        self.reset(0)

    def reset(self, now):

        self.state = "IDLE"

        self.since = now
        self.summoned = now

        self.owner = ""
        self.other = ""

        self.last_grip = now
        self.last_other = now

        self.knot = (
            self.grip + [0, self.span * .22]
        )

        self.release = self.knot.copy()

        self.touch_since = None
        self.open_since = None

        self.manual = False

        self.cooldown = now + .6

        self.grip_hand = None
        self.string_hand = None

    def start(self, now, hand=None):

        self.reset(now)

        self.state = "GROW"

        self.manual = hand is None

        if hand is not None:

            self.grip = hand.palm.copy()

            self.owner = hand.label

        else:

            self.grip = np.array([
                self.w * .5,
                self.h * .32
            ])

        self.knot = self.rest(now)
        self.grip_hand = hand

    def change(self, state, now):

        self.state = state
        self.since = now

    def width(self, now):

        return self.span * (
            .16 + .84 * ease(
                (now - self.summoned) / GROW
            )
        )

    def rest(self, now):

        return self.grip + [
            0,
            self.width(now) * .22
        ]

    # Keyboard preview

    def space(self, now):

        if self.state == "IDLE":

            self.start(now)

        elif (
            self.manual
            and self.state == "READY"
        ):

            self.knot = self.rest(now) + [
                0,
                self.span * .16
            ]

            self.change("DRAW", now)

        elif (
            self.manual
            and self.state == "DRAW"
            and now - self.since >= REVEAL
        ):

            self.release = self.knot.copy()

            self.change("SKY", now)

    def update(self, now, dt, hands, face):

        self.grip_hand = None
        self.string_hand = None

        # ==================================
        # FOREHEAD TOUCH DETECTION
        # ==================================

        if self.state == "IDLE":

            if face is None or now < self.cooldown:

                self.touch_since = None

                return

            x, y, w, h = face

            forehead = np.array([
                x + w * .5,
                y + h * .13
            ])

            hits = [

                a for a in hands

                if np.any(

                    np.linalg.norm(

                        (
                            a.points[
                                [0, 4, 8, 9, 12, 16, 20]
                            ] - forehead
                        ) / [w * .66, h * .48],

                        axis=1

                    ) < 1

                )

            ]

            if not hits:

                self.touch_since = None

                return

            hand = min(

                hits,

                key=lambda a: np.linalg.norm(
                    a.palm - forehead
                )

            )

            if self.touch_since is None:

                self.touch_since = now

            if now - self.touch_since >= .16:

                self.start(now, hand)

            return

        # ==================================
        # CELESTIAL SKY ANIMATION
        # ==================================

        if self.state == "SKY":

            if now - self.since >= SKY_WAIT:

                self.change("BURST", now)

            return

        if self.state == "BURST":

            if now - self.since >= BURST:

                self.reset(now)

            return

        # ==================================
        # TRACK ORIGINAL SUMMONING HAND
        # ==================================

        if not self.manual:

            choices = [

                a for a in hands

                if not self.owner
                or a.label == self.owner

            ]

            grip = min(

                choices,

                key=lambda a: np.linalg.norm(
                    a.palm - self.grip
                ),

                default=None

            )

            if (

                grip is not None

                and np.linalg.norm(
                    grip.palm - self.grip
                ) < self.span * .65

            ):

                self.grip += (

                    grip.palm - self.grip

                ) * min(1, dt * 15)

                self.grip_hand = grip

                self.last_grip = now

            if now - self.last_grip > LOST:

                self.reset(now)

                return

        # ==================================
        # BOW GROWTH
        # ==================================

        if (

            self.state == "GROW"

            and now - self.summoned >= GROW

        ):

            self.change("READY", now)

        if self.state in ("GROW", "READY"):

            self.knot = self.rest(now)

        if (

            self.manual

            or self.state == "GROW"

            or self.grip_hand is None

        ):

            return

        rest = self.rest(now)

        # ==================================
        # LOWER HAND ONLY
        # ==================================

        lower = [

            a for a in hands

            if a is not self.grip_hand

            and a.pinch_point[1]
            > self.grip[1] + self.span * .10

        ]

        # ==================================
        # SECOND HAND ACTIVATION
        # ==================================

        if self.state == "READY":

            options = [

                a for a in lower

                if a.ratio < CLOSE

                and abs(
                    a.pinch_point[0] - rest[0]
                ) < self.span * .28

                and abs(
                    a.pinch_point[1] - rest[1]
                ) < self.span * .21

            ]

            if options:

                hand = min(

                    options,

                    key=lambda a: np.linalg.norm(
                        a.pinch_point - rest
                    )

                )

                self.other = hand.label

                self.last_other = now

                self.open_since = None

                self.change("DRAW", now)

        # ==================================
        # STRING AND LIGHT ANIMATION
        # ==================================

        if self.state == "DRAW":

            options = [

                a for a in lower

                if not self.other
                or a.label == self.other

            ]

            hand = min(

                options,

                key=lambda a: np.linalg.norm(
                    a.pinch_point - self.knot
                ),

                default=None

            )

            if hand is None:

                self.open_since = None

                if now - self.last_other > .45:

                    self.change("READY", now)

                    self.knot = self.rest(now)

                return

            self.string_hand = hand

            self.last_other = now

            # Only the second hand opens the
            # celestial animation.

            if hand.ratio > OPEN:

                if self.open_since is None:

                    self.open_since = now

                if now - self.open_since >= .07:

                    if now - self.since >= REVEAL:

                        self.release = (
                            self.knot.copy()
                        )

                        self.change("SKY", now)

                    else:

                        self.change("READY", now)

                        self.knot = self.rest(now)

            else:

                self.open_since = None

                target = np.clip(

                    hand.pinch_point,

                    rest + [
                        -self.span * .20,
                        0
                    ],

                    rest + [
                        self.span * .20,
                        self.span * .40
                    ]

                )

                self.knot += (

                    target - self.knot

                ) * min(1, dt * 18)


# ==========================================
# VISUAL EFFECTS ENGINE
# ==========================================

class VFX:

    def __init__(self, w, h):

        self.w = w
        self.h = h

        self.yy, self.xx = np.mgrid[
            :h, :w
        ].astype(np.float32)

        rng = np.random.default_rng(37)

        self.rain = rng.random((280, 4))

        self.sparks = rng.random((270, 3))

        self.cloud = rng.random(
            (10, 20)
        ).astype(np.float32)

        # Curved golden ornamental limbs

        self.shape = np.vstack((

            curve(
                (0, 0),
                (.12, .005),
                (.23, .12),
                (.34, .14)
            ),

            curve(
                (.34, .14),
                (.42, .16),
                (.48, .12),
                (.5, .22)
            )[1:]

        ))

    # ======================================
    # CINEMATIC BLOOM
    # ======================================

    def glow(self, frame, layer):

        small = cv2.resize(

            layer,

            (
                max(1, self.w // 3),
                max(1, self.h // 3)
            )

        )

        soft = cv2.resize(

            cv2.GaussianBlur(
                small, (17, 17), 0
            ),

            (self.w, self.h)

        )

        return cv2.add(

            cv2.addWeighted(
                frame,
                1,
                soft,
                1.15,
                0
            ),

            layer

        )

    # ======================================
    # DIM DIVINE HEAD AURA
    # ======================================

    def aura(self, frame, face, amount):

        if face is None or amount <= 0:

            return frame

        x, y, w, h = face

        cx = x + w * .5
        cy = y + h * .40

        d = np.hypot(

            (self.xx - cx) / max(1, w * .86),

            (self.yy - cy) / max(1, h * .84)

        )

        halo = (

            .19 * np.exp(
                -((d - 1.1) / .36)**2
            )

            + .08 * np.exp(
                -((d - 1.45) / .65)**2
            )

        )

        # Keep the glow away from the
        # central facial region.

        mask = np.clip(
            (d - .80) / .22,
            0,
            1
        )

        return tint(

            frame,

            (55, 157, 235),

            halo * mask * amount

        )

    # ======================================
    # THUNDERSTORM
    # ======================================

    def storm(self, frame, amount, t):

        if amount < .005:

            return frame

        dark = (

            frame.astype(np.float32)

            * [.78, .59, .49]

        ).astype(np.uint8)

        # Moving cloud texture

        z = t * .48

        n = int(z)

        f = z - n

        noise = (

            (1 - f) * np.roll(
                self.cloud, n, 1
            )

            + f * np.roll(
                self.cloud, n + 1, 1
            )

        )

        noise = cv2.resize(

            noise,

            (self.w, self.h),

            interpolation=cv2.INTER_CUBIC

        )

        a = (

            np.clip(
                (noise - .22) * .9,
                0,
                .65
            )

            * np.clip(
                1 - self.yy / (self.h * .65),
                0,
                1
            )

        )

        dark = tint(
            dark,
            (49, 42, 38),
            a
        )

        frame = mix(frame, dark, amount)

        layer = np.zeros_like(frame)

        # Animated rainfall

        for u, v, z, k in self.rain:

            x = int(

                (
                    u * self.w
                    + t * (40 + 70 * k)
                ) % (self.w + 60)

            ) - 30

            y = int(

                (
                    v * self.h
                    + t * (220 + 480 * z)
                ) % (self.h + 60)

            ) - 30

            length = int(9 + 29 * z)

            c = int(25 + 85 * z)

            cv2.line(

                layer,

                (x, y),

                (
                    x - length // 3,
                    y - length
                ),

                (c + 15, c, c),

                1,

                cv2.LINE_AA

            )

        # Animated branching lightning

        phase = t % 7

        if 5.0 < phase < 6.0:

            strength = math.sin(
                math.pi * (phase - 5)
            )**2

            rng = np.random.default_rng(
                int(t // 7) + 55
            )

            x = self.w * .76

            points = [(x, 0)]

            for i in range(1, 11):

                x += rng.uniform(
                    -.055, .055
                ) * self.w

                points.append(
                    (x, i * self.h * .044)
                )

            c = tuple(

                int(v * strength)

                for v in (230, 211, 170)

            )

            line(layer, points, c, 2)

            for i in (3, 6):

                x, y = points[i]

                line(

                    layer,

                    [
                        (x, y),
                        (x - 19, y + 15),
                        (x - 40, y + 36)
                    ],

                    c

                )

        return cv2.addWeighted(

            frame,

            1,

            layer,

            amount * .8,

            0

        )

    # ======================================
    # GOLDEN BOW ARTWORK
    # ======================================

    def bow(self, frame, layer, g, s, knot):

        g = np.asarray(g, dtype=float)

        # Sculpted divine recurve silhouette
        shape = np.vstack([

            curve(
                (0, 0),
                (.10, -.018),
                (.17, -.015),
                (.24, .055)
            ),

            curve(
                (.24, .055),
                (.32, .135),
                (.40, .19),
                (.445, .155)
            )[1:],

            curve(
                (.445, .155),
                (.48, .13),
                (.51, .17),
                (.50, .22)
            )[1:]

        ])

        # Symmetrical golden limbs
        for sign in (-1, 1):

            p = g + shape * [sign * s, s]

            tangent = np.gradient(p, axis=0)

            tangent /= np.maximum(
                np.linalg.norm(
                    tangent, axis=1
                )[:, None],
                1e-6
            )

            normal = np.column_stack(
                (-tangent[:, 1], tangent[:, 0])
            )

            u = np.linspace(0, 1, len(p))

            # Variable thickness and tapered tips
            half = s * (
                .011 + .020 * np.sin(np.pi * u)**1.3
            )

            half *= 1 - .82 * u**4

            def ribbon(lo, hi, color):

                a = p + normal * (half * lo)[:, None]
                b = p + normal * (half * hi)[:, None]

                poly = np.rint(
                    np.vstack([a, b[::-1]])
                ).astype(np.int32)

                cv2.fillPoly(
                    frame,
                    [poly],
                    color,
                    cv2.LINE_AA
                )

            # Dark bronze outline
            ribbon(-1, 1, (10, 28, 53))

            # Antique golden body
            ribbon(-.90, .90, (23, 82, 148))

            # Polished metallic edges
            ribbon(-.76, -.30, (63, 176, 235))
            ribbon(-.55, -.39, (153, 223, 255))

            # Central gold surface
            ribbon(-.30, .28, (30, 115, 196))

            # Metallic shadows
            ribbon(.28, .71, (12, 54, 110))

            # Golden outer highlights
            ribbon(.71, .88, (53, 169, 248))

            # Ornamental golden bands
            for j in (18, 38, 58, 78, 96):

                c = p[j]

                v = normal[j] * half[j]

                a = tangent[j] * max(
                    2, s * .011
                )

                band = np.rint([
                    c - a - v,
                    c + a - v,
                    c + a + v,
                    c - a + v
                ]).astype(np.int32)

                cv2.fillConvexPoly(
                    frame,
                    band,
                    (28, 95, 165),
                    cv2.LINE_AA
                )

                cv2.polylines(
                    frame,
                    [band],
                    True,
                    (115, 213, 255),
                    1,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    pt(c),
                    max(1, int(s * .004)),
                    LIGHT,
                    -1,
                    cv2.LINE_AA
                )

            # Subtle divine glow along golden edges
            line(
                layer,
                p - normal * (half * .55)[:, None],
                (0, 27, 65),
                1
            )

            # Decorative golden tips
            cv2.circle(
                frame,
                pt(p[-1]),
                max(1, int(s * .005)),
                GOLD,
                -1,
                cv2.LINE_AA
            )

        # =====================================
        # EXISTING STRING ANIMATION
        # =====================================

        left = g + [-s * .50, s * .22]
        right = g + [s * .50, s * .22]

        line(
            frame,
            [left, knot, right],
            (34, 91, 142),
            max(1, int(s * .006))
        )

        line(
            layer,
            [left, knot, right],
            (60, 150, 210),
            1
        )

        # =====================================
        # CARVED CENTRAL HANDLE
        # =====================================

        a = g + [-s * .072, 0]
        b = g + [s * .072, 0]

        # Dark handle
        line(
            frame,
            [a, b],
            (13, 29, 48),
            s * .047
        )

        # Handle surface
        line(
            frame,
            [a, b],
            (38, 62, 91),
            s * .033
        )

        # Decorative grip wrapping
        for x in np.linspace(a[0], b[0], 10):

            line(
                frame,
                [
                    (x - 2, g[1] - s * .016),
                    (x + 2, g[1] + s * .016)
                ],
                (70, 131, 178),
                1
            )

        # Golden collars on both sides of handle
        for sign in (-1, 1):

            c = g + [sign * s * .083, 0]

            line(
                frame,
                [
                    c + [-s * .008, 0],
                    c + [s * .008, 0]
                ],
                (29, 110, 190),
                s * .058
            )

            line(
                frame,
                [
                    c + [0, -s * .023],
                    c + [0, s * .023]
                ],
                (139, 223, 255),
                2
            )

    # ======================================
    # DIVINE LIGHT FORMATION
    # ======================================

    def light(
        self,
        layer,
        knot,
        length,
        reveal=1.
    ):

        x, y = knot

        length *= clamp(reveal)

        if length < 2:

            return

        # Negative Y means towards the sky.

        tip = y - length

        line(

            layer,

            [(x, y), (x, tip)],

            (0, 110, 245),

            7

        )

        line(

            layer,

            [(x, y), (x, tip)],

            LIGHT,

            2

        )

        q = min(1., length / 32)

        poly = np.array(

            [

                (x, tip - 10*q),

                (x - 9*q, tip + 15*q),

                (x, tip + 8*q),

                (x + 9*q, tip + 15*q)

            ],

            np.int32

        )

        cv2.fillPoly(

            layer,

            [poly],

            LIGHT,

            cv2.LINE_AA

        )

        if reveal > .8:

            for sign in (-1, 1):

                line(

                    layer,

                    [

                        (x, y),

                        (
                            x + sign * 8,
                            y - 18
                        ),

                        (x, y - 14)

                    ],

                    GOLD,

                    2

                )

    # ======================================
    # HAND OCCLUSION
    # ======================================

    def occlude(self, frame, base, hand):

        if hand is None:

            return frame

        mask = np.zeros(
            frame.shape[:2],
            np.uint8
        )

        hull = cv2.convexHull(

            np.rint(
                hand.points
            ).astype(np.int32)

        )

        cv2.fillConvexPoly(

            mask,

            hull,

            255

        )

        mask = cv2.GaussianBlur(

            mask,

            (5, 5),

            0

        ).astype(np.float32) / 255

        return np.clip(

            frame * (1 - mask[..., None])

            + base * mask[..., None],

            0,

            255

        ).astype(np.uint8)

    # ======================================
    # MASSIVE FULL-SCREEN ENERGY BLOOM
    # ======================================

    def burst(self, frame, p):

        p = clamp(p)

        d = np.hypot(

            self.xx - self.w * .5,

            self.yy - self.h * .12

        )

        diag = math.hypot(
            self.w,
            self.h
        )

        reach = diag * 1.55 * ease(
            p / .32
        )

        fade = 1 - ease(
            (p - .34) / .66
        )

        alpha = np.clip(

            (reach - d) / (diag * .18),

            0,

            1

        ) * fade * .93

        frame = tint(

            frame,

            (126, 208, 255),

            alpha

        )

        layer = np.zeros_like(frame)

        # Screen-wide celestial particles

        for u, v, z in self.sparks:

            a = u * math.tau

            r = diag * p * (.4 + v)

            x = (

                self.w * .5

                + math.cos(a) * r

            )

            y = (

                self.h * .12

                + math.sin(a) * r

            )

            c = tuple(

                int(k * fade * ease(p / .08))

                for k in LIGHT

            )

            line(

                layer,

                [

                    (

                        x - math.cos(a) * 24*z,

                        y - math.sin(a) * 24*z

                    ),

                    (x, y)

                ],

                c,

                1 + int(z * 2)

            )

        return self.glow(frame, layer)

    # ======================================
    # MAIN EFFECT RENDERER
    # ======================================

    def render(self, frame, seq, face, now):

        state = seq.state

        if state == "IDLE":

            return frame

        age = now - seq.summoned

        # Rain starts after 3.5 seconds.

        amount = ease(
            (age - GROW) / .8
        )

        if state == "BURST":

            amount *= 1 - ease(
                (now - seq.since) / BURST
            )

        frame = self.storm(
            frame,
            amount,
            age
        )

        aura_amount = ease(age / .7)

        if state == "BURST":

            aura_amount *= 1 - ease(
                (now - seq.since) / BURST
            )

        frame = self.aura(
            frame,
            face,
            aura_amount
        )

        if state == "BURST":

            return self.burst(

                frame,

                (now - seq.since) / BURST

            )

        layer = np.zeros_like(frame)

        if state in (
            "GROW",
            "READY",
            "DRAW"
        ):

            base = frame.copy()

            s = seq.width(now)

            self.bow(

                frame,

                layer,

                seq.grip,

                s,

                seq.knot

            )

            if state == "DRAW":

                self.light(

                    layer,

                    seq.knot,

                    s * .57,

                    (now - seq.since) / REVEAL

                )

            frame = self.glow(
                frame,
                layer
            )

            # Restore the hands over the
            # digital artwork.

            frame = self.occlude(

                frame,

                base,

                seq.grip_hand

            )

            return self.occlude(

                frame,

                base,

                seq.string_hand

            )

        if state == "SKY":

            p = ease(
                (now - seq.since) / .65
            )

            x, y = seq.release

            self.light(

                layer,

                (

                    x,

                    y + (-seq.span - y) * p

                ),

                seq.span * .57

            )

            return self.glow(
                frame,
                layer
            )

        return frame


# ==========================================
# FACE AND FOREHEAD TRACKER
# ==========================================

class FaceTracker:

    def __init__(self):

        directory = getattr(

            getattr(cv2, "data", None),

            "haarcascades",

            ""

        )

        path = Path(directory) / (
            "haarcascade_frontalface_default.xml"
        )

        self.detector = (

            cv2.CascadeClassifier(str(path))

            if path.is_file()

            else None

        )

        self.box = None

        self.last = -100.

        self.next = 0.

    def update(self, frame, now):

        if (

            self.detector is None

            or self.detector.empty()

        ):

            return None

        if now >= self.next:

            self.next = now + .16

            gray = cv2.equalizeHist(

                cv2.cvtColor(

                    frame,

                    cv2.COLOR_BGR2GRAY

                )

            )

            faces = self.detector.detectMultiScale(

                gray,

                1.12,

                4,

                minSize=(48, 48)

            )

            if len(faces):

                box = np.array(

                    max(

                        faces,

                        key=lambda b: b[2]*b[3]

                    ),

                    float

                )

                if (

                    self.box is None

                    or now - self.last > 1.5

                ):

                    self.box = box

                else:

                    self.box = (

                        self.box * .65

                        + box * .35

                    )

                self.last = now

        return (

            self.box

            if now - self.last < 1.5

            else None

        )


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    import mediapipe as mp

    model = Path(__file__).with_name(
        "hand_landmarker.task"
    )

    if not model.is_file():

        raise FileNotFoundError(

            "Put hand_landmarker.task "
            "beside this script."

        )

    options = mp.tasks.vision.HandLandmarkerOptions(

        base_options=mp.tasks.BaseOptions(

            model_asset_path=str(model)

        ),

        running_mode=mp.tasks.vision.RunningMode.VIDEO,

        num_hands=2,

        min_hand_detection_confidence=.4,

        min_hand_presence_confidence=.4,

        min_tracking_confidence=.4

    )

    detector = (

        mp.tasks.vision.HandLandmarker

        .create_from_options(options)

    )

    camera = cv2.VideoCapture(0)

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH, 640
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT, 480
    )

    face_tracker = FaceTracker()

    seq = None
    vfx = None
    face = None

    timestamp = -1

    previous = time.monotonic()

    debug = False

    try:

        if not camera.isOpened():

            raise RuntimeError(
                "Cannot open webcam"
            )

        while True:

            ok, frame = camera.read()

            if not ok:

                break

            frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            now = time.monotonic()

            dt = max(
                .001,
                min(.1, now - previous)
            )

            previous = now

            if (

                seq is None

                or (w, h) != (seq.w, seq.h)

            ):

                seq = Sequence(w, h)

                vfx = VFX(w, h)

            # Face tracking

            detected = face_tracker.update(
                frame,
                now
            )

            if detected is not None:

                face = detected

            elif seq.state == "IDLE":

                face = None

            # Hand tracking

            rgb = cv2.cvtColor(

                frame,

                cv2.COLOR_BGR2RGB

            )

            timestamp = max(

                timestamp + 1,

                time.monotonic_ns() // 1000000

            )

            image = mp.Image(

                image_format=mp.ImageFormat.SRGB,

                data=rgb

            )

            result = detector.detect_for_video(

                image,

                timestamp

            )

            hands = parse_hands(
                result,
                w,
                h
            )

            # Update animation

            seq.update(

                now,

                dt,

                hands,

                detected

            )

            aura_face = face

            if aura_face is None and seq.manual:

                aura_face = (

                    w * .38,

                    h * .24,

                    w * .24,

                    h * .33

                )

            frame = vfx.render(

                frame,

                seq,

                aura_face,

                now

            )

            # ==================================
            # STATUS DISPLAY
            # ==================================

            messages = {

                "IDLE":
                    "Touch forehead to summon",

                "GROW":
                    "Summoning | rain in %.1fs"
                    % max(
                        0,
                        GROW - (now - seq.summoned)
                    ),

                "READY":
                    "Lower-hand pinch near golden ribbon",

                "DRAW": (

                    "Light forming %.1fs"

                    % max(
                        0,
                        REVEAL - (now - seq.since)
                    )

                    if now - seq.since < REVEAL

                    else
                    "Open lower-hand pinch for sky effect"

                ),

                "SKY":
                    "Celestial light",

                "BURST":
                    "Celestial bloom"

            }

            text = messages[seq.state]

            # ==================================
            # DEBUG MODE
            # ==================================

            if debug:

                for a in hands:

                    cv2.circle(

                        frame,

                        pt(a.palm),

                        5,

                        (0, 255, 0),

                        -1

                    )

                    cv2.circle(

                        frame,

                        pt(a.pinch_point),

                        4,

                        (255, 255, 0),

                        -1

                    )

                    cv2.putText(

                        frame,

                        f"{a.label} {a.ratio:.2f}",

                        pt(a.palm + [0, 16]),

                        0,

                        .48,

                        (0, 255, 0),

                        1

                    )

                if detected is not None:

                    x, y, fw, fh = map(
                        int, detected
                    )

                    cv2.rectangle(

                        frame,

                        (x, y),

                        (x + fw, y + fh),

                        (0, 255, 0),

                        1

                    )

            cv2.putText(

                frame,

                "ASTRA | " + text,

                (12, 25),

                0,

                .55,

                LIGHT,

                1,

                cv2.LINE_AA

            )

            cv2.putText(

                frame,

                f"Hands {len(hands)}/2 | "
                f"Face {detected is not None} | "
                "SPACE preview | D debug | R reset | Q quit",

                (10, h - 12),

                0,

                .40,

                LIGHT,

                1,

                cv2.LINE_AA

            )

            cv2.imshow(

                "ASTRA - Celestial VFX",

                frame

            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            if key == ord("r"):

                seq.reset(now)

            if key == ord("d"):

                debug = not debug

            if key == 32:

                seq.space(now)

    finally:

        camera.release()

        detector.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    main()