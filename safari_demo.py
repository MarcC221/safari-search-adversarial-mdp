"""Pygame window for the safari live demo.

The window only draws and handles the buttons. Every route, game and policy is computed by the
functions defined in safari.ipynb, with the numbers chosen in the window. Start it from the
notebook's last cell:

    import safari_demo
    safari_demo.run(globals())

In the window: pick a lens, change numbers with < and >, predict, then press RUN.
Nothing moves until you ask: Next / Back go one step at a time (or the right / left arrow keys),
Play runs it (SPACE does too). Each step says in words what just happened.
Keys: R restart, N new day (game: other starting places, MDP: other luck at the fords), ESC quit.
"""
import random

import pygame

SCALE, MARGIN, PANEL, HEIGHT = 46, 45, 420, 680
GREY, BROWN, RIVER = (150, 150, 150), (139, 69, 19), (173, 216, 230)
BLUE, ORANGE, GOLD, GREEN, YELLOW = (30, 80, 200), (255, 140, 0), (255, 200, 0), (60, 179, 113), (255, 215, 0)

SETTINGS = [
    ("lens", None, ["search", "game", "mdp"]),
    ("instance", "search", ["small", "medium", "large"]),
    ("algorithm", "search", ["dfs", "bfs", "ucs", "greedy", "astar"]),
    ("heuristic", "search", ["h1", "h2", "h_bad"]),
    ("P_STUCK", "mdp", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
    ("GAMMA", "mdp", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
    ("photo rewards", "mdp", ["on", "off"]),
    ("DEPTH", "game", [1, 2, 3, 4, 5, 6]),
    ("SUNSET", "game", [40, 50, 60, 70, 80, 90, 100, 120]),
    ("you think the rival is", "game", ["smart", "random"]),
    ("the rival really is", "game", ["smart", "random"]),
]
NUMBERS = ["P_STUCK", "GAMMA", "DEPTH", "SUNSET"]


class Demo:
    def __init__(self, nb, start=None):
        self.nb = nb
        self.original = {name: nb[name] for name in NUMBERS}
        self.value = {"lens": "search", "instance": "large", "algorithm": "astar", "heuristic": "h2",
                      "you think the rival is": "smart", "the rival really is": "smart", "photo rewards": "on",
                      **self.original}
        self.value.update(start or {})
        self.original_rewards = dict(nb.get("PHOTO_REWARD", {}))
        self.night, self.paused, self.changed, self.computing = 0, True, False, True
        self.buttons, self.run_button, self.frames, self.k = [], None, [], 0
        self.step_buttons = {}
        xs = [x for x, y in nb["PLACES"].values()]
        ys = [y for x, y in nb["PLACES"].values()]
        self.x0, self.y1 = min(xs), max(ys)

    def pixel(self, place):
        x, y = self.nb["PLACES"][place]
        return (MARGIN + (x - self.x0) * SCALE, MARGIN + (self.y1 - y) * SCALE)


    def options(self, name):
        values = next(v for setting, _, v in SETTINGS if setting == name)
        return values if self.value[name] in values else sorted(values + [self.value[name]])

    def change(self, name, step):
        values = self.options(name)
        i = values.index(self.value[name]) + step
        if 0 <= i < len(values):
            self.value[name] = values[i]
            if name == "lens":
                self.computing = True
            else:
                self.changed = True

    def compute(self):
        for name in NUMBERS:
            self.nb[name] = self.value[name]
        if self.original_rewards:
            on = self.value["photo rewards"] == "on"
            self.nb["PHOTO_REWARD"] = {a: (r if on else 0) for a, r in self.original_rewards.items()}
        lens = self.value["lens"]
        self.frames = {"search": self.search_frames, "game": self.game_frames, "mdp": self.mdp_frames}[lens]()
        self.k, self.changed, self.computing = 0, False, False
        self.paused = True
        self.step_ms = max(300, min(700, 15000 // len(self.frames)))
        self.next_step = pygame.time.get_ticks() + self.step_ms

    def step(self, delta):
        """One step forward (+1) or back (-1), and stop playing."""
        self.paused = True
        self.k = max(0, min(len(self.frames) - 1, self.k + delta))

    def play(self):
        if self.paused and self.k == len(self.frames) - 1:
            self.k = 0
        self.paused = not self.paused
        self.next_step = pygame.time.get_ticks() + self.step_ms

    def restore(self):
        for name in NUMBERS:
            self.nb[name] = self.original[name]
        if self.original_rewards:
            self.nb["PHOTO_REWARD"] = dict(self.original_rewards)


    def search_frames(self):
        nb, v = self.nb, self.value
        animals = nb[v["instance"].upper()]
        h = nb[v["heuristic"]] if v["algorithm"] in ("greedy", "astar") else None
        g, route, expanded = nb["search"](animals, v["algorithm"], h)
        name = v["algorithm"] + (f" with {v['heuristic']}" if h else "")
        header = [f"SEARCH: {name}", f"{len(nb['all_states'](animals))} reachable states",
                  f"day: {g} minutes, {expanded} states expanded"]
        frames, state, minutes = [], (nb["LODGE"], ()), 0
        for k, place in enumerate(route):
            event = [f"the jeep leaves the lodge to photograph {len(animals)} animals"]
            if k:
                before = state
                minutes += nb["cost"](state, place, animals)
                state = nb["result"](state, place, animals)
                event = [f"drove {route[k - 1]} -> {place} ({nb['DRIVE'][(route[k - 1], place)]} min)"]
                for animal in set(state[1]) - set(before[1]):
                    event.append(f"photographed the {animal} ({nb['PHOTO_TIME'][animal]} min)")
                if k == len(route) - 1:
                    event.append("back at the lodge with every photo: goal reached")
            frames.append({"jeeps": [(route[:k + 1], BLUE)], "wanted": animals, "owners": {a: BLUE for a in state[1]},
                           "arrows": None, "event": event,
                           "lines": header + [f"photos {len(state[1])} / {len(animals)}", f"minutes so far: {minutes}"]})
        return frames

    def game_frames(self):
        nb, v = self.nb, self.value
        you = "minimax" if v["you think the rival is"] == "smart" else "expectimax"
        rival = "optimal" if v["the rival really is"] == "smart" else "random"
        start_you, start_rival = (nb["LODGE"], nb["LODGE"]) if self.night == 0 else \
            nb["starts"][self.night % len(nb["starts"])]
        final, history = nb["play_game"](start_you, start_rival, you, rival, nb["SEED"] + self.night)
        frames = []
        lodge = nb["LODGE"]
        for k, s in enumerate(history):
            owners = {a: BLUE for a in s[4]}
            owners.update({a: ORANGE for a in s[5]})
            lines = [f"GAME: you ({you}) vs rival ({rival})", f"depth {nb['DEPTH']}, sunset at {nb['SUNSET']} min",
                     "photos count only back at the lodge by sunset",
                     f"blue = you: clock {s[1]}, photos {len(s[4])}" + (", at the lodge" if s[0] == lodge else ""),
                     f"orange = rival: clock {s[3]}, photos {len(s[5])}" + (", at the lodge" if s[2] == lodge else "")]
            if k == len(history) - 1:
                for name, place, clock, photos in [("you", s[0], s[1], s[4]), ("rival", s[2], s[3], s[5])]:
                    home = place == lodge and clock <= nb["SUNSET"]
                    lines.append(f"{name}: {len(photos) if home else 0} photo(s) count"
                                 + ("" if home else " (not home by sunset)"))
                lines.append(f"FINAL SCORE (you - rival): {final:+d}")
            frames.append({"jeeps": [([x[0] for x in history[:k + 1]], BLUE), ([x[2] for x in history[:k + 1]], ORANGE)],
                           "wanted": nb["GAME_ANIMALS"], "owners": owners, "arrows": None, "lines": lines,
                           "event": self.game_event(history, k)})
        return frames

    def game_event(self, history, k):
        """In words: which jeep moved at step k, and what it did."""
        nb, s = self.nb, history[k]
        if k == 0:
            return [f"you start at the {s[0]}, the rival at the {s[2]}", "the jeep with the earlier clock moves first"]
        before = history[k - 1]
        if (s[0], s[1]) != (before[0], before[1]):
            who, place_before, place, clock, new = "you", before[0], s[0], s[1], set(s[4]) - set(before[4])
        else:
            who, place_before, place, clock, new = "rival", before[2], s[2], s[3], set(s[5]) - set(before[5])
        if place == place_before:
            event = [f"{who}: parked at the lodge, day over (clock {clock})"]
        else:
            event = [f"{who}: drove {place_before} -> {place} ({nb['DRIVE'][(place_before, place)]} min), clock {clock}"]
        for animal in new:
            event.append(f"{who}: called and photographed the {animal}")
        if k == len(history) - 1:
            event.append("sunset: the afternoon is over")
        return event

    def one_day(self, policy, p_stuck):
        """Follow a policy for one random day, using the notebook's transitions."""
        nb = self.nb
        rng = random.Random(nb["SEED"] + self.night)
        s, minutes, stuck = (nb["LODGE"], ()), 0, 0
        steps = [(s, nb["LODGE"], 0, 0, False, "")]
        while s != "home" and minutes < 600:
            here, place = s[0], policy[s]
            outcomes = nb["transitions"](s, place, p_stuck)
            _, nxt, _, t = rng.choices(outcomes, weights=[o[0] for o in outcomes])[0]
            jammed = nxt == s
            minutes, stuck = minutes + t, stuck + jammed
            if jammed:
                event = f"tried the ford {here} -> {place}: STUCK, {t} min lost"
            elif nxt == "home":
                event = f"drove {here} -> {place}: home with every photo"
            else:
                event = f"drove {here} -> {place} ({nb['DRIVE'][(here, place)]} min)"
                for animal in sorted(set(nxt[1]) - set(s[1])):
                    paid = nb.get("PHOTO_REWARD", {}).get(animal, 0)
                    event += f", photographed the {animal} ({nb['PHOTO_TIME'][animal]} min" + (f", +{paid})" if paid else ")")
            s = nxt
            steps.append((s, place if s == "home" or not jammed else steps[-1][1], minutes, stuck, jammed, event))
        return steps

    def mdp_frames(self):
        nb = self.nb
        p_stuck, start = nb["P_STUCK"], (nb["LODGE"], ())
        V, _ = nb["value_iteration"](p_stuck)
        policies = {"A* plan": nb["plan_as_policy"](nb["search"](nb["MDP_ANIMALS"], "astar", nb["h2"])[1]),
                    "MDP policy": nb["best_actions"](V, p_stuck)}
        expected = {name: nb["evaluate_policy"](policy, p_stuck)[start] for name, policy in policies.items()}
        days = {name: self.one_day(policy, p_stuck) for name, policy in policies.items()}
        header = [f"MDP: P_STUCK {p_stuck}, GAMMA {nb['GAMMA']}, photo rewards {self.value['photo rewards']}",
                  "blue: A* plan (thinks fords never fail)", "orange: MDP policy (knows the odds)"]
        frames = []
        for k in range(max(len(steps) for steps in days.values())):
            lines, jeeps, event = list(header), [], []
            for name, colour in [("A* plan", BLUE), ("MDP policy", ORANGE)]:
                steps = days[name]
                s, place, minutes, stuck, jammed, what = steps[min(k, len(steps) - 1)]
                jeeps.append(([x[1] for x in steps[:k + 1]], colour))
                if k == 0:
                    event.append(f"{name}: leaves the lodge")
                elif k < len(steps):
                    event.append(f"{name}: {what}")
                else:
                    event.append(f"{name}: already home")
                status = "home" if s == "home" else "STUCK at the ford!" if jammed else ""
                lines += [f"{name}: {status}", f"   {minutes} minutes, stuck {stuck} time(s)",
                          f"   expected return {expected[name]:.1f}"]
            s = days["MDP policy"][min(k, len(days["MDP policy"]) - 1)][0]
            photos = tuple(sorted(nb["MDP_ANIMALS"])) if s == "home" else s[1]
            arrows = {state[0]: a for state, a in policies["MDP policy"].items() if state[1] == photos}
            frames.append({"jeeps": jeeps, "wanted": nb["MDP_ANIMALS"], "owners": {a: ORANGE for a in photos},
                           "arrows": arrows, "lines": lines, "event": event})
        return frames


    def click(self, pos):
        for rect, name, step in self.buttons:
            if rect.collidepoint(pos):
                self.change(name, step)
        if self.run_button and self.run_button.collidepoint(pos):
            self.computing = True
        if self.frames:
            if "back" in self.step_buttons and self.step_buttons["back"].collidepoint(pos):
                self.step(-1)
            if "next" in self.step_buttons and self.step_buttons["next"].collidepoint(pos):
                self.step(+1)
            if "play" in self.step_buttons and self.step_buttons["play"].collidepoint(pos):
                self.play()

    def key(self, key):
        if key == pygame.K_RIGHT and self.frames:
            self.step(+1)
        elif key == pygame.K_LEFT and self.frames:
            self.step(-1)
        elif key == pygame.K_SPACE and self.frames:
            self.play()
        elif key == pygame.K_r:
            self.k, self.paused = 0, True
        elif key == pygame.K_n and self.value["lens"] != "search":
            self.night += 1
            self.computing = True

    def tick(self):
        if self.frames and not self.paused and pygame.time.get_ticks() >= self.next_step:
            if self.k < len(self.frames) - 1:
                self.k += 1
                self.next_step = pygame.time.get_ticks() + self.step_ms
            else:
                self.paused = True


    def draw(self, screen, font, small):
        nb = self.nb
        screen.fill((250, 248, 240))
        river_x = MARGIN + (7.5 - self.x0) * SCALE
        pygame.draw.rect(screen, RIVER, pygame.Rect(river_x - 13, 0, 26, HEIGHT))
        f = self.frames[self.k] if self.frames else None
        for a, b, minutes in nb["ROADS"]:
            pa, pb = self.pixel(a), self.pixel(b)
            pygame.draw.line(screen, BROWN if nb["is_ford"](a, b) else GREY, pa, pb, 3 if nb["is_ford"](a, b) else 2)
            mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
            screen.blit(small.render(str(minutes), True, (110, 110, 110)), mid)
        if f:
            for place, nxt in (f["arrows"] or {}).items():
                self.arrow(screen, self.pixel(place), self.pixel(nxt))
            for trail, colour in f["jeeps"]:
                if len(trail) > 1:
                    pygame.draw.lines(screen, colour, False, [self.pixel(p) for p in trail], 4)
        for place in nb["PLACES"]:
            x, y = self.pixel(place)
            animal = nb["ANIMAL_AT"].get(place)
            fill = GREEN if place == nb["LODGE"] else GOLD if f and animal in f["wanted"] else (255, 255, 255)
            pygame.draw.circle(screen, fill, (x, y), 11)
            pygame.draw.circle(screen, (0, 0, 0), (x, y), 11, 1)
            if f and animal in f["owners"]:
                pygame.draw.circle(screen, f["owners"][animal], (x, y), 15, 4)
            label = place + (f" ({animal})" if animal else "")
            text = small.render(label, True, (0, 0, 0))
            screen.blit(text, text.get_rect(center=(x, y + 22)))
        if f:
            sizes = [10, 7]
            for i in range(len(f["jeeps"])):
                trail, colour = f["jeeps"][i]
                size = sizes[i]
                pygame.draw.rect(screen, colour, pygame.Rect(self.pixel(trail[-1])[0] - size,
                                                             self.pixel(trail[-1])[1] - size, 2 * size, 2 * size))
        self.draw_panel(screen, font)

    def draw_panel(self, screen, font):
        x, y = screen.get_width() - PANEL + 10, 12
        self.buttons = []
        for name, lens, _ in SETTINGS:
            if lens not in (None, self.value["lens"]):
                continue
            screen.blit(font.render(name, True, (0, 0, 0)), (x, y))
            screen.blit(font.render(str(self.value[name]), True, BLUE), (x + 225, y))
            for dx, label, step in [(325, "<", -1), (365, ">", 1)]:
                rect = pygame.Rect(x + dx, y - 3, 28, 22)
                pygame.draw.rect(screen, (225, 225, 225), rect)
                screen.blit(font.render(label, True, (0, 0, 0)), (rect.x + 9, rect.y + 3))
                self.buttons.append((rect, name, step))
            y += 27
        y += 5
        self.run_button = pygame.Rect(x, y, 393, 30)
        pygame.draw.rect(screen, YELLOW if self.changed else (200, 230, 200), self.run_button)
        label = "computing..." if self.computing else "RUN (settings changed)" if self.changed else "RUN"
        screen.blit(font.render(label, True, (0, 0, 0)), (x + 10, y + 8))
        y += 40
        self.step_buttons = {}
        for name, dx, width, label in [("back", 0, 120, "< Back"), ("play", 135, 120, "Pause" if not self.paused else "Play"),
                                       ("next", 270, 123, "Next >")]:
            rect = pygame.Rect(x + dx, y, width, 30)
            pygame.draw.rect(screen, (210, 225, 245), rect)
            pygame.draw.rect(screen, BLUE, rect, 1)
            text = font.render(label, True, (0, 0, 0))
            screen.blit(text, text.get_rect(center=rect.center))
            self.step_buttons[name] = rect
        y += 40
        if self.frames:
            event = [part for line in self.frames[self.k].get("event", []) for part in self.wrap(font, line)]
            box = pygame.Rect(x - 4, y - 4, 401, 24 + 21 * len(event))
            pygame.draw.rect(screen, (255, 248, 210), box)
            screen.blit(font.render(f"step {self.k} / {len(self.frames) - 1}", True, BLUE), (x, y))
            y += 21
            for line in event:
                screen.blit(font.render(line, True, (0, 0, 0)), (x, y))
                y += 21
            y += 12
        lines = self.frames[self.k]["lines"] if self.frames else []
        lines = lines + ["", "<- / -> one step   SPACE play / pause", "R restart   N new day   ESC quit"]
        for line in [part for line in lines for part in self.wrap(font, line)]:
            screen.blit(font.render(line, True, (0, 0, 0)), (x, y))
            y += 21

    def wrap(self, font, line, width=PANEL - 20):
        """Split a line that is too wide for the panel onto several lines."""
        parts, current = [], ""
        for word in line.split(" "):
            attempt = word if not current else current + " " + word
            if font.size(attempt)[0] <= width or not current:
                current = attempt
            else:
                parts.append(current)
                current = "     " + word
        return parts + [current]

    def arrow(self, screen, start, end):
        x1, y1 = start
        x2, y2 = end
        tip = (x1 + 0.4 * (x2 - x1), y1 + 0.4 * (y2 - y1))
        pygame.draw.line(screen, (60, 60, 60), start, tip, 2)
        dx, dy = x2 - x1, y2 - y1
        length = max((dx * dx + dy * dy) ** 0.5, 1)
        ux, uy = dx / length, dy / length
        base = (tip[0] - 10 * ux, tip[1] - 10 * uy)
        pygame.draw.polygon(screen, (60, 60, 60), [tip, (base[0] - 6 * uy, base[1] + 6 * ux),
                                                   (base[0] + 6 * uy, base[1] - 6 * ux)])


def run(nb, start=None):
    """Open the window. nb is the notebook's globals(), so the window uses its functions.
    start: optional first choices, e.g. {"lens": "mdp"} (demo.py passes its flags here)."""
    pygame.init()
    demo = Demo(nb, start)
    xs = [x for x, y in nb["PLACES"].values()]
    width = int(2 * MARGIN + (max(xs) - min(xs)) * SCALE) + PANEL
    screen = pygame.display.set_mode((width, HEIGHT))
    pygame.display.set_caption("Safari Photographer: live demo")
    font, small = pygame.font.SysFont(None, 22), pygame.font.SysFont(None, 18)
    clock = pygame.time.Clock()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
                if event.type == pygame.KEYDOWN:
                    demo.key(event.key)
                if event.type == pygame.MOUSEBUTTONDOWN:
                    demo.click(event.pos)
            if demo.computing:
                demo.draw(screen, font, small)
                pygame.display.flip()
                demo.compute()
            demo.tick()
            demo.draw(screen, font, small)
            pygame.display.flip()
            clock.tick(30)
    finally:
        demo.restore()
        pygame.quit()
