"""
Chimera Genesis — Easier Survival + Night Visibility + Right Sidebar
- Easier sim: persistent water, gentler cold, more fruit in Spring, lower tiger pressure, easier mating
- Better night: lighter overlay + adjustable brightness + light halos around agents/creator
- Sidebar: always-visible right-side bar with green Vegetation bar and other resource bars
- Still includes: seasons, day/night, neuroevolution (NN DNA), LoS + memory, tribes/signals, tools, random spawns, combat
"""

import math
import random
from typing import List, Tuple, Optional, Dict
import numpy as np
import pygame

# =========================
# Config (edit as needed)
# =========================
CONFIG = {
    # Wider screen for sidebar
    "SCREEN_WIDTH": 1100,
    "SCREEN_HEIGHT": 600,
    "GRID_WIDTH": 30,
    "GRID_HEIGHT": 30,
    "BACKGROUND_COLOR": (12, 12, 18),
    "GRID_COLOR": (44, 48, 62),

    # Pacing (adjustable at runtime with -/=)
    "FPS": 36,

    # Night overlay defaults and limits (adjust with [ and ])
    "NIGHT_ALPHA_BASE": 90,     # was darker; now lighter default
    "NIGHT_ALPHA_MIN": 20,
    "NIGHT_ALPHA_MAX": 160,

    # Day/Night + Seasons
    "DAY_DURATION": 900,        # frames per full day
    "SEASON_DURATION": 4,       # number of days per season
    "COLD_DRAIN_NIGHT": 0.02,   # softer night cold drain
    "COLD_DRAIN_WINTER": 0.04,  # softer winter cold drain

    # Easier survival
    "PERSISTENT_WATER": True,   # drinking water does not remove it

    # Neural Net + Evolution
    "VISION_BASE": 3,           # base radius for vision encoding grid (2r+1)^2 inputs
    "HEARING_RANGE": 6,
    "NN": {
        "HIDDEN_SIZES": [32, 16],
        "MUTATION_RATE": 0.06,
        "MUTATION_MAG": 0.12,
    },

    # Genetics and reproduction (easier)
    "GENETICS": {
        "REPRO_ENERGY_THRESHOLD": 60.0,  # lower threshold
        "REPRO_COOLDOWN": 160,           # shorter cooldown
        "REPRO_COST": 15.0,              # cheaper mating
        "TRIBE_MUTATION_CHANCE": 0.02,
        "PASSIVE_REPRO_CHANCE": 0.50,    # more likely passive co-location mating
    },
    "MAX_AGENTS": 70,                    # higher cap

    # Sensory noise (easier to perceive)
    "SENSORY_NOISE": {
        "BLIND_FRAME_CHANCE": 0.03,      # less frequent blind ticks
        "MISS_ENTITY_CHANCE": 0.10,      # miss fewer entities
    },

    # Random spawns
    "RANDOM_SPAWN": {
        "ENABLED": True,
        "INTERVAL_TICKS": 150,
        "PROBABILITY": 0.60,
        "TABLE": [
            ("Rabbit", 0.44),
            ("Tree",   0.22),
            ("Bird",   0.18),
            ("Water",  0.15),
            ("Rock",   0.05),
            ("Tiger",  0.01),  # rarer
        ],
    },

    # Sidebar width (right side)
    "SIDEBAR_WIDTH": 250,
}

# Mirror keys per scaffold
SCREEN_WIDTH = CONFIG["SCREEN_WIDTH"]
SCREEN_HEIGHT = CONFIG["SCREEN_HEIGHT"]
GRID_WIDTH = CONFIG["GRID_WIDTH"]
GRID_HEIGHT = CONFIG["GRID_HEIGHT"]
BACKGROUND_COLOR = CONFIG["BACKGROUND_COLOR"]
GRID_COLOR = CONFIG["GRID_COLOR"]

GRAVEYARD = []  # entries: {"age": int, "tribe": int}
SEASONS = ["Spring", "Summer", "Autumn", "Winter"]

# =========================
# Sprite system (optional)
# =========================
SPRITES: Dict[str, Optional[pygame.Surface]] = {}
SCALED_SPRITES: Dict[str, Optional[pygame.Surface]] = {}

def try_load_sprite(name: str, path: str):
    try:
        img = pygame.image.load(path).convert_alpha()
        SPRITES[name] = img
    except Exception:
        SPRITES[name] = None

def init_sprites():
    try_load_sprite("agent",    "assets/agent.png")
    try_load_sprite("tiger",    "assets/tiger.png")
    try_load_sprite("tree",     "assets/tree.png")
    try_load_sprite("hardnut",  "assets/hardnut.png")
    try_load_sprite("water",    "assets/water.png")
    try_load_sprite("rock",     "assets/rock.png")
    try_load_sprite("nut",      "assets/nut.png")
    try_load_sprite("creator",  "assets/creator.png")
    try_load_sprite("rabbit",   "assets/rabbit.png")
    try_load_sprite("bird",     "assets/bird.png")
    try_load_sprite("berries",  "assets/berries.png")

def scale_sprites(cell_w: int, cell_h: int):
    SCALED_SPRITES.clear()
    for name, img in SPRITES.items():
        if img is None:
            SCALED_SPRITES[name] = None
        else:
            SCALED_SPRITES[name] = pygame.transform.smoothscale(img, (cell_w, cell_h))

def blit_sprite_or_shape(surface: pygame.Surface, rect: pygame.Rect, sprite_name: Optional[str], fallback_draw_fn):
    sp = SCALED_SPRITES.get(sprite_name) if sprite_name else None
    if sp is not None:
        surface.blit(sp, rect.topleft)
    else:
        fallback_draw_fn(surface, rect)

# =========================
# Utility
# =========================
def clamp(v, lo, hi): return max(lo, min(hi, v))
def sign(n: int) -> int: return (n > 0) - (n < 0)
def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int: return abs(a[0]-b[0]) + abs(a[1]-b[1])

def bresenham_line(x0, y0, x1, y1):
    dx = abs(x1 - x0); sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0); sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    pts = []
    while True:
        pts.append((x, y))
        if x == x1 and y == y1: break
        e2 = 2 * err
        if e2 >= dy:
            err += dy; x += sx
        if e2 <= dx:
            err += dx; y += sy
    return pts

# =========================
# World
# =========================
class World:
    def __init__(self, config: dict):
        self.screen_width = config["SCREEN_WIDTH"]
        self.screen_height = config["SCREEN_HEIGHT"]
        self.grid_width = config["GRID_WIDTH"]
        self.grid_height = config["GRID_HEIGHT"]
        self.config = config

        # Cell sizing
        self.cell_w = (self.screen_width - config["SIDEBAR_WIDTH"]) / self.grid_width
        self.cell_h = self.screen_height / self.grid_height
        self.CELL_SIZE = (self.cell_w, self.cell_h)

        # Entities
        self.entities: List[Entity] = []
        self.grid = [[[] for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]

        # Time & environment
        self.ticks = 0
        self.world_clock = 0
        self.is_day = True
        self.day_progress = 0.0
        self.day_index = 0
        self.season = "Spring"

        # Signals (ephemeral per tick)
        self.signals = []

        # Debug flags
        self.show_grid = True
        self.random_spawns_enabled = self.config["RANDOM_SPAWN"]["ENABLED"]

        # Night brightness scale
        self.night_alpha_scale = 1.0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.grid_width and 0 <= y < self.grid_height

    def world_to_screen_rect(self, x: int, y: int) -> pygame.Rect:
        # Reserve right sidebar: the grid renders in the left area only
        left_offset = 0
        left = int(round(left_offset + x * self.cell_w))
        top = int(round(y * self.cell_h))
        right = int(round(left_offset + (x + 1) * self.cell_w))
        bottom = int(round((y + 1) * self.cell_h))
        return pygame.Rect(left, top, max(1, right - left), max(1, bottom - top))

    def add_entity(self, entity):
        entity.world = self
        self.entities.append(entity)
        if self.in_bounds(entity.x, entity.y):
            self.grid[entity.y][entity.x].append(entity)

    def remove_entity(self, entity):
        if entity in self.entities:
            self.entities.remove(entity)
        if hasattr(entity, "x") and hasattr(entity, "y") and self.in_bounds(entity.x, entity.y):
            cell = self.grid[entity.y][entity.x]
            if entity in cell:
                cell.remove(entity)
        entity.world = None

    def move_entity(self, entity, new_x: int, new_y: int):
        if not hasattr(entity, "x") or not hasattr(entity, "y"):
            return
        if not self.in_bounds(new_x, new_y):
            return
        if self.in_bounds(entity.x, entity.y):
            cell = self.grid[entity.y][entity.x]
            if entity in cell:
                cell.remove(entity)
        entity.x, entity.y = new_x, new_y
        self.grid[new_y][new_x].append(entity)

    def update_environment(self):
        day_len = self.config["DAY_DURATION"]
        self.day_progress = (self.world_clock % day_len) / float(day_len)
        self.is_day = self.day_progress < 0.5
        if self.world_clock % day_len == 0 and self.world_clock > 0:
            self.day_index += 1
        season_idx = (self.day_index // self.config["SEASON_DURATION"]) % len(SEASONS)
        self.season = SEASONS[season_idx]

    def effective_vision(self, base: int) -> int:
        # At night, reduce to ~75% instead of half (easier)
        if self.is_day:
            return base
        return max(1, int(math.ceil(base * 0.75)))

    def has_shelter(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        for e in self.grid[y][x]:
            if isinstance(e, (Tree, HardNutTree)):
                return True
        return False

    def apply_cold(self, entity, base_drain: float):
        extra = 0.0
        if not self.is_day:
            extra += self.config["COLD_DRAIN_NIGHT"]
        if self.season == "Winter":
            extra += self.config["COLD_DRAIN_WINTER"]
        if extra > 0 and not self.has_shelter(entity.x, entity.y):
            entity.energy = max(0.0, entity.energy - extra)

    # Stats
    def get_agents(self): return [e for e in self.entities if isinstance(e, Agent)]
    def get_tigers(self): return [e for e in self.entities if isinstance(e, Tiger)]
    def get_rabbits(self): return [e for e in self.entities if isinstance(e, Rabbit)]
    def get_birds(self): return [e for e in self.entities if isinstance(e, Bird)]
    def get_waters(self): return [e for e in self.entities if isinstance(e, Water)]
    def get_trees_with_fruit(self): return [e for e in self.entities if isinstance(e, Tree) and e.has_fruit]

    def agent_stats(self):
        agents = self.get_agents()
        n = len(agents)
        if n == 0:
            return {"count": 0, "avg_vision": 0.0, "avg_strength": 0.0}
        avg_vision = sum(a.vision_range_base for a in agents) / n
        avg_strength = sum(a.strength for a in agents) / n
        return {"count": n, "avg_vision": avg_vision, "avg_strength": avg_strength}

    def avg_lifespan(self):
        if not GRAVEYARD:
            return 0.0
        return sum(g["age"] for g in GRAVEYARD) / len(GRAVEYARD)

    # Signals
    def broadcast(self, tribe_id: int, sig_type: str, pos: Tuple[int, int]):
        self.signals.append({"tribe": tribe_id, "type": sig_type, "pos": pos, "tick": self.world_clock})

    def heard_signal(self, tribe_id: int, x: int, y: int):
        hr = self.config["HEARING_RANGE"]
        heard_food = False
        heard_danger = False
        for s in self.signals:
            if s["tribe"] != tribe_id: continue
            if self.world_clock != s["tick"]: continue
            if manhattan((x, y), s["pos"]) <= hr:
                if s["type"] == "food": heard_food = True
                elif s["type"] == "danger": heard_danger = True
        return heard_food, heard_danger

    # Random spawns (seasonally weighted)
    def random_spawn_tick(self):
        rs = self.config["RANDOM_SPAWN"]
        if not self.random_spawns_enabled:
            return
        if self.world_clock % rs["INTERVAL_TICKS"] != 0:
            return
        if random.random() > rs["PROBABILITY"]:
            return
        table = list(rs["TABLE"])
        if self.season == "Spring":
            table = [(n, w * (1.8 if n in ("Rabbit", "Bird") else 1.2 if n == "Tree" else w)) for n, w in table]
        elif self.season == "Winter":
            table = [(n, w * (0.7 if n in ("Rabbit", "Bird", "Tree") else w)) for n, w in table]
        total = sum(w for _, w in table)
        r = random.random() * total
        upto, pick = 0.0, None
        for name, w in table:
            if upto + w >= r:
                pick = name; break
            upto += w
        if pick is None:
            return
        x = random.randint(0, self.grid_width - 1)
        y = random.randint(0, self.grid_height - 1)
        if pick == "Rabbit": self.add_entity(Rabbit(x, y))
        elif pick == "Tree": self.add_entity(Tree(x, y))
        elif pick == "Bird": self.add_entity(Bird(x, y))
        elif pick == "Water": self.add_entity(Water(x, y))
        elif pick == "Rock": self.add_entity(Rock(x, y))
        elif pick == "Tiger": self.add_entity(Tiger(x, y))

    def seasonal_vegetation_tick(self):
        for e in self.entities:
            if isinstance(e, Tree):
                if self.season == "Winter":
                    e.has_fruit = False
                elif self.season == "Spring":
                    if not e.has_fruit and random.random() < 0.05:  # higher fruiting chance
                        e.has_fruit = True

# =========================
# Entity base + Items
# =========================
class Entity:
    def __init__(self, x: int, y: int):
        self.x = x; self.y = y
        self.world: Optional[World] = None
    def move(self, dx: int, dy: int):
        if self.world: self.world.move_entity(self, self.x + dx, self.y + dy)
    def draw(self, surface: pygame.Surface):
        # Safe fallback (never crash)
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        pygame.draw.rect(surface, (220, 50, 200), rect.inflate(-rect.width * 0.6, -rect.height * 0.6))
    @property
    def blocks_los(self) -> bool: return False

class Tree(Entity):
    COLOR = (46, 204, 113)
    def __init__(self, x: int, y: int, has_fruit: bool = True):
        super().__init__(x, y); self.has_fruit = has_fruit
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            inner = r.inflate(-int(r.width * 0.15), -int(r.height * 0.15))
            color = self.COLOR if self.has_fruit else (30, 130, 85)
            pygame.draw.rect(surf, color, inner, border_radius=3)
        blit_sprite_or_shape(surface, rect, "tree", fallback)
    @property
    def blocks_los(self) -> bool: return True

class HardNutTree(Entity):
    COLOR = (120, 200, 120)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            inner = r.inflate(-int(r.width * 0.10), -int(r.height * 0.10))
            pygame.draw.rect(surf, self.COLOR, inner, border_radius=2)
            dot = r.inflate(-int(r.width * 0.7), -int(r.height * 0.7))
            pygame.draw.circle(surf, (180, 140, 70), dot.center, max(2, dot.width // 2))
        blit_sprite_or_shape(surface, rect, "hardnut", fallback)
    @property
    def blocks_los(self) -> bool: return True

class Water(Entity):
    COLOR = (41, 128, 185)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            inner = r.inflate(-int(r.width * 0.15), -int(r.height * 0.15))
            pygame.draw.rect(surf, self.COLOR, inner, border_radius=3)
        blit_sprite_or_shape(surface, rect, "water", fallback)

class Rock(Entity):
    COLOR = (120, 120, 130)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            inner = r.inflate(-int(r.width * 0.4), -int(r.height * 0.4))
            pygame.draw.rect(surf, self.COLOR, inner, border_radius=3)
        blit_sprite_or_shape(surface, rect, "rock", fallback)
    @property
    def blocks_los(self) -> bool: return True

class Nut(Entity):
    COLOR = (200, 160, 90)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            inner = r.inflate(-int(r.width * 0.6), -int(r.height * 0.6))
            pygame.draw.rect(surf, self.COLOR, inner, border_radius=2)
        blit_sprite_or_shape(surface, rect, "nut", fallback)

class Berries(Entity):
    COLOR = (180, 50, 180)
    def __init__(self, x: int, y: int):
        super().__init__(x, y)
        self.energy_value = 15.0  # Energy provided when eaten
        self.amount = 3  # Number of berries available
    
    def pick(self) -> float:
        """Pick berries, returning energy gained"""
        if self.amount > 0:
            self.amount -= 1
            return self.energy_value
        return 0.0
    
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            # Draw multiple small berries
            for i in range(min(self.amount, 3)):  # Show up to 3 berries
                offset_x = (i - 1) * (r.width // 4)
                cx = r.centerx + offset_x
                cy = r.centery + (0 if i == 1 else -r.height // 4 if i == 0 else r.height // 4)
                radius = max(2, int(min(r.width, r.height) * 0.15))
                pygame.draw.circle(surf, self.COLOR, (cx, cy), radius)
        blit_sprite_or_shape(surface, rect, "berries", fallback)

class Creator(Entity):
    COLOR = (255, 235, 59)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            cx, cy = r.center; radius = int(min(r.width, r.height) * 0.35)
            pygame.draw.circle(surf, self.COLOR, (cx, cy), radius)
        blit_sprite_or_shape(surface, rect, "creator", fallback)

# =========================
# Animals
# =========================
class Rabbit(Entity):
    COLOR = (155, 118, 83)
    def __init__(self, x: int, y: int):
        super().__init__(x, y)
        self.energy = 100.0; self.health = 35.0; self.strength = 2
        self.move_counter = 0
    def update(self):
        if self.world is None:
            return
        self.move_counter = (self.move_counter + 1) % 2  # Move every 2 ticks
        if self.move_counter == 0:
            dx, dy = random.choice([(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)])
            if dx or dy: self.move(dx, dy)
        self.energy = max(0.0, self.energy - 0.08)
        self.world.apply_cold(self, 0.0)
        if self.health <= 0: self.world.remove_entity(self)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            cx, cy = r.center; radius = max(2, int(min(r.width, r.height) * 0.25))
            pygame.draw.circle(surf, self.COLOR, (cx, cy), radius)
        blit_sprite_or_shape(surface, rect, "rabbit", fallback)

class Bird(Entity):
    COLOR = (0, 200, 200)
    def __init__(self, x: int, y: int, is_flying: bool = True):
        super().__init__(x, y)
        self.is_flying = is_flying; self.energy = 100.0
        self.rest_timer = random.randint(120, 240)
        self.move_counter = 0
    def _nearest_tree(self):
        if self.world is None:
            return None
        nearest, best = None, 1e9
        for e in self.world.entities:
            if isinstance(e, (Tree, HardNutTree)):
                d = manhattan((self.x, self.y), (e.x, e.y))
                if d < best: best, nearest = d, e
        return nearest
    def update(self):
        if self.world is None:
            return
        if self.is_flying:
            self.move_counter = (self.move_counter + 1) % 3  # Move every 3 ticks
            if self.move_counter == 0:
                dx, dy = random.choice([(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)])
                if dx or dy: self.move(dx, dy)
            self.energy = max(0.0, self.energy - 0.10)
            self.rest_timer -= 1
            if self.rest_timer <= 0:
                t = self._nearest_tree()
                if t:
                    self.move(t.x - self.x, t.y - self.y)
                    self.is_flying = False
                    self.rest_timer = random.randint(120, 240)
        else:
            if random.random() < 0.005:
                self.is_flying = True
        self.world.apply_cold(self, 0.0)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            if self.is_flying:
                cx, cy = r.center; radius = max(2, int(min(r.width, r.height) * 0.22))
                pygame.draw.circle(surf, self.COLOR, (cx, cy), radius)
            else:
                inner = r.inflate(-int(r.width * 0.6), -int(r.height * 0.6))
                pygame.draw.rect(surf, self.COLOR, inner, border_radius=2)
        blit_sprite_or_shape(surface, rect, "bird", fallback)

class Tiger(Entity):
    COLOR = (255, 100, 40)
    def __init__(self, x: int, y: int):
        super().__init__(x, y)
        self.health = 180.0; self.energy = 120.0
        self.speed = 2; self.strength = 18   # lower damage
        self.vision_range_base = 6          # slightly less range
        self.move_counter = 0
    def visible_entities(self):
        if self.world is None:
            return []
        w = self.world; r = w.effective_vision(self.vision_range_base); ents = []
        for yy in range(max(0, self.y - r), min(w.grid_height - 1, self.y + r) + 1):
            for xx in range(max(0, self.x - r), min(w.grid_width - 1, self.x + r) + 1):
                if (xx, yy) == (self.x, self.y): continue
                los = bresenham_line(self.x, self.y, xx, yy)
                blocked = False
                for (lx, ly) in los[1:-1]:
                    for e in w.grid[ly][lx]:
                        if e.blocks_los: blocked = True; break
                    if blocked: break
                if not blocked:
                    ents.extend([e for e in w.grid[yy][xx] if e is not self])
        return ents
    def update(self):
        if self.world is None:
            return
        w = self.world
        self.energy = max(0.0, self.energy - 0.05)
        w.apply_cold(self, 0.0)
        vis = self.visible_entities()
        prey = [e for e in vis if isinstance(e, (Agent, Rabbit))]
        if prey:
            target = min(prey, key=lambda e: manhattan((self.x, self.y), (e.x, e.y)))
            # Move every 2 ticks instead of every tick
            self.move_counter = (self.move_counter + 1) % 2
            if self.move_counter == 0:
                for _ in range(max(1, int(self.speed))):
                    dx = sign(target.x - self.x); dy = sign(target.y - self.y)
                    if dx == 0 and dy == 0: break
                    self.move(dx, dy)
        else:
            # Move every 3 ticks instead of every tick
            self.move_counter = (self.move_counter + 1) % 3
            if self.move_counter == 0:
                dx, dy = random.choice([(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)])
                if dx or dy: self.move(dx, dy)
    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            cx, cy = r.center; radius = int(min(r.width, r.height) * 0.42)
            pygame.draw.circle(surf, self.COLOR, (cx, cy), radius)
        blit_sprite_or_shape(surface, rect, "tiger", fallback)

# =========================
# Neural Network
# =========================
class NeuralNetwork:
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        self.shapes = [input_size] + list(hidden_sizes) + [output_size]
        self.weights = []; self.biases = []
        for i in range(len(self.shapes) - 1):
            fan_in = self.shapes[i]; fan_out = self.shapes[i+1]
            limit = math.sqrt(6 / (fan_in + fan_out))
            W = np.random.uniform(-limit, limit, (fan_out, fan_in)).astype(np.float32)
            b = np.zeros((fan_out, 1), dtype=np.float32)
            self.weights.append(W); self.biases.append(b)
    def forward(self, x_vec: np.ndarray) -> np.ndarray:
        a = x_vec.reshape(-1, 1).astype(np.float32)
        for i in range(len(self.weights)):
            W, b = self.weights[i], self.biases[i]
            z = W @ a + b
            a = np.tanh(z) if i < len(self.weights) - 1 else z
        return a.flatten()
    def clone(self):
        nn = NeuralNetwork(1, [], 1)
        nn.shapes = list(self.shapes)
        nn.weights = [W.copy() for W in self.weights]
        nn.biases = [b.copy() for b in self.biases]
        return nn
    @staticmethod
    def crossover(a: "NeuralNetwork", b: "NeuralNetwork") -> "NeuralNetwork":
        assert a.shapes == b.shapes
        child = NeuralNetwork(1, [], 1)
        child.shapes = list(a.shapes)
        child.weights = [(Wa if random.random() < 0.5 else Wb).copy() for Wa, Wb in zip(a.weights, b.weights)]
        child.biases  = [(ba if random.random() < 0.5 else bb).copy() for ba, bb in zip(a.biases, b.biases)]
        return child
    def mutate(self, rate: float, mag: float):
        for i in range(len(self.weights)):
            W = self.weights[i]
            mask = (np.random.rand(*W.shape) < rate)
            delta = (np.random.uniform(-mag, mag, W.shape)).astype(np.float32)
            W += delta * mask; self.weights[i] = W
        for i in range(len(self.biases)):
            b = self.biases[i]
            mask = (np.random.rand(*b.shape) < rate)
            delta = (np.random.uniform(-mag, mag, b.shape)).astype(np.float32)
            b += delta * mask; self.biases[i] = b

# =========================
# Agent (Neural)
# =========================
TRIBE_PALETTE = [(235, 80, 80), (80, 235, 130), (80, 170, 235), (220, 180, 80), (180, 120, 220), (230, 130, 180)]

class Agent(Entity):
    COLOR = (240, 240, 240)
    ACTIONS = ["MOVE_N","MOVE_E","MOVE_S","MOVE_W","EAT","ATTACK","MATE","BROADCAST_FOOD","BROADCAST_DANGER","PICKUP","USE_ITEM"]
    
    # Enhanced action space for smarter agents
    SMART_ACTIONS = [
        "MOVE_N", "MOVE_E", "MOVE_S", "MOVE_W",
        "EAT", "ATTACK", "MATE", "BROADCAST_FOOD", "BROADCAST_DANGER",
        "PICKUP", "USE_ITEM", "MOVE_TO_FOOD", "MOVE_TO_WATER", 
        "MOVE_TO_SHELTER", "FLEE", "HUNT", "EXPLORE", "REST"
    ]

    def __init__(self, x: int, y: int, nn: Optional[NeuralNetwork] = None, tribe_id: Optional[int] = None):
        super().__init__(x, y)
        self.health = 100.0; self.energy = 100.0; self.thirst = 100.0; self.age = 0
        self.speed = 1; self.strength = 10; self.vision_range_base = CONFIG["VISION_BASE"]
        self.tribe_id = tribe_id if tribe_id is not None else random.randint(0, len(TRIBE_PALETTE)-1)
        self.repro_cooldown = 0
        self.held: Optional[Entity] = None
        self.memory: List[Tuple[str, Tuple[int, int], int]] = []
        self.nn = nn or self._init_brain()
        self.last_action = None
        self.action_cooldown = 0
        self.strategy = "SURVIVE"  # SURVIVE, REPRODUCE, EXPLORE, DEFEND
        self.target_pos = None
        self.fear_level = 0.0
        self.hunger_level = 0.0
        self.thirst_level = 0.0

    def _init_brain(self) -> NeuralNetwork:
        vr = self.vision_range_base; vision_cells = (2*vr+1)**2
        # Extended input size for more complex decision making
        input_size = 3 + 2 + 4 + vision_cells + 4  # stats + hearing + memory + vision + strategy inputs
        return NeuralNetwork(input_size, CONFIG["NN"]["HIDDEN_SIZES"], len(self.SMART_ACTIONS))

    def los_visible_cells(self, radius: int) -> set:
        if self.world is None:
            return set()
        w = self.world; vis = set()
        minx, maxx = max(0, self.x - radius), min(w.grid_width - 1, self.x + radius)
        miny, maxy = max(0, self.y - radius), min(w.grid_height - 1, self.y + radius)
        for yy in range(miny, maxy + 1):
            for xx in range(minx, maxx + 1):
                if (xx, yy) == (self.x, self.y):
                    vis.add((xx, yy)); continue
                line = bresenham_line(self.x, self.y, xx, yy)
                blocked = False
                for (lx, ly) in line[1:-1]:
                    for e in w.grid[ly][lx]:
                        if e.blocks_los: blocked = True; break
                    if blocked: break
                if not blocked: vis.add((xx, yy))
        return vis

    def sensory_noise_mask(self) -> Tuple[bool, float]:
        if self.world is None:
            return False, 0.0
        n = self.world.config["SENSORY_NOISE"]
        return random.random() < n["BLIND_FRAME_CHANCE"], n["MISS_ENTITY_CHANCE"]

    def _encode_cell(self, ents: List[Entity]) -> float:
        v = 0.0
        for e in ents:
            if isinstance(e, Tiger): v = min(v, -1.0)
            elif isinstance(e, (Nut, Rabbit, Tree)):
                if isinstance(e, Tree) and not e.has_fruit: continue
                v = max(v, 1.0)
            elif isinstance(e, Water): v = max(v, 0.8)
            elif isinstance(e, Agent) and e is not self: v = max(v, 0.55 if e.tribe_id == self.tribe_id else 0.45)
            elif isinstance(e, HardNutTree): v = max(v, 0.25)
            elif isinstance(e, Rock): v = max(v, 0.15)
            elif isinstance(e, Bird): v = max(v, 0.4 if not e.is_flying else 0.2)
            elif isinstance(e, Berries): v = max(v, 0.6)
        return v

    def _find_nearest_resource(self, resource_type):
        """Find nearest resource of specified type"""
        if self.world is None:
            return None
        nearest = None
        best_dist = float('inf')
        for e in self.world.entities:
            is_target = False
            if resource_type == "FOOD":
                is_target = (isinstance(e, (Nut, Rabbit, Tree)) and 
                           (not isinstance(e, Tree) or e.has_fruit) or
                           isinstance(e, Berries))
            elif resource_type == "WATER":
                is_target = isinstance(e, Water)
            elif resource_type == "SHELTER":
                is_target = isinstance(e, (Tree, HardNutTree))
            elif resource_type == "MATE":
                is_target = (isinstance(e, Agent) and e.tribe_id == self.tribe_id and 
                           e is not self and e.repro_cooldown <= 0)
            
            if is_target:
                dist = manhattan((self.x, self.y), (e.x, e.y))
                if dist < best_dist:
                    best_dist = dist
                    nearest = e
        return nearest

    def _find_nearest_threat(self):
        """Find nearest threat (tiger or enemy agent)"""
        if self.world is None:
            return None
        nearest = None
        best_dist = float('inf')
        for e in self.world.entities:
            is_threat = False
            if isinstance(e, Tiger):
                is_threat = True
            elif isinstance(e, Agent) and e.tribe_id != self.tribe_id:
                is_threat = True
            
            if is_threat:
                dist = manhattan((self.x, self.y), (e.x, e.y))
                if dist < best_dist:
                    best_dist = dist
                    nearest = e
        return nearest

    def _assess_situation(self):
        """Assess current situation to determine strategy"""
        if self.world is None:
            return "SURVIVE"
            
        # Calculate needs
        self.hunger_level = 1.0 - (self.energy / 100.0)
        self.thirst_level = 1.0 - (self.thirst / 100.0)
        self.fear_level = 0.0
        
        # Check for nearby threats
        threat = self._find_nearest_threat()
        if threat:
            dist = manhattan((self.x, self.y), (threat.x, threat.y))
            if dist < 5:  # Close threat
                self.fear_level = 1.0 - (dist / 5.0)
        
        # Determine strategy based on state
        if self.fear_level > 0.7:
            return "FLEE"
        elif self.hunger_level > 0.7 or self.thirst_level > 0.7:
            return "SURVIVE"
        elif self.energy > 80 and self.thirst > 80 and self.repro_cooldown <= 0:
            return "REPRODUCE"
        else:
            return "EXPLORE"

    def build_inputs(self) -> np.ndarray:
        if self.world is None:
            return np.array([])
        w = self.world; vr_base = self.vision_range_base; vision_cells = (2*vr_base+1)**2
        stats = np.array([self.health/100.0, self.energy/100.0, self.thirst/100.0], dtype=np.float32)
        heard_food, heard_danger = w.heard_signal(self.tribe_id, self.x, self.y)
        hearing = np.array([1.0 if heard_food else 0.0, 1.0 if heard_danger else 0.0], dtype=np.float32)
        def mem_dir(kind:str):
            for (k, pos, ttl) in reversed(self.memory):
                if k == kind:
                    dx = clamp((pos[0]-self.x)/max(1.0, vr_base), -1.0, 1.0)
                    dy = clamp((pos[1]-self.y)/max(1.0, vr_base), -1.0, 1.0)
                    return dx, dy
            return 0.0, 0.0
        mfx, mfy = mem_dir("food"); mtx, mty = mem_dir("tiger")
        memory_vec = np.array([mfx, mfy, mtx, mty], dtype=np.float32)
        
        # Strategy inputs
        strategy_vec = np.array([
            self.hunger_level,
            self.thirst_level,
            self.fear_level,
            1.0 if self.repro_cooldown <= 0 else 0.0
        ], dtype=np.float32)

        blind, miss = self.sensory_noise_mask()
        grid_vals = np.zeros(vision_cells, dtype=np.float32)
        if not blind:
            eff_r = w.effective_vision(vr_base); visible = self.los_visible_cells(eff_r)
            idx = 0
            for dy in range(-vr_base, vr_base+1):
                for dx in range(-vr_base, vr_base+1):
                    cx, cy = self.x + dx, self.y + dy
                    if (cx, cy) == (self.x, self.y) or not w.in_bounds(cx, cy):
                        grid_vals[idx] = 0.0
                    else:
                        if (cx, cy) in visible:
                            ents = [e for e in w.grid[cy][cx] if e is not self]
                            grid_vals[idx] = 0.0 if random.random() < miss else self._encode_cell(ents)
                        else:
                            grid_vals[idx] = 0.0
                    idx += 1

        return np.concatenate([stats, hearing, memory_vec, grid_vals, strategy_vec], dtype=np.float32)

    def update(self):
        if self.world is None:
            return
        self.age += 1
        
        # Update needs
        self.energy = max(0.0, self.energy - 0.08)  # Slight adjustment
        self.thirst = max(0.0, self.thirst - 0.12)  # Slight adjustment
        if self.repro_cooldown > 0: self.repro_cooldown -= 1
        
        # Update action cooldown
        if self.action_cooldown > 0: self.action_cooldown -= 1

        if self.energy <= 0 or self.thirst <= 0:
            self.health = max(0.0, self.health - 0.5)
        if self.health <= 0:
            GRAVEYARD.append({"age": self.age, "tribe": self.tribe_id})
            self.world.remove_entity(self); return

        self.world.apply_cold(self, 0.0)
        
        # Assess situation and determine strategy
        self.strategy = self._assess_situation()

        inputs = self.build_inputs()
        outputs = self.nn.forward(inputs)
        action_idx = int(np.argmax(outputs))
        action = self.SMART_ACTIONS[action_idx] if action_idx < len(self.SMART_ACTIONS) else "MOVE_N"
        
        # Execute action with enhanced intelligence
        self._execute_smart_action(action)
        
        self._update_memory()
        self._passive_repro_check()

    def _move_steps(self, dx: int, dy: int):
        for _ in range(max(1, int(self.speed))): self.move(dx, dy)

    def _execute_smart_action(self, action):
        """Execute enhanced actions with smarter behavior"""
        if self.world is None:
            return
        if action == "MOVE_N": self._move_steps(0, -1)
        elif action == "MOVE_E": self._move_steps(1, 0)
        elif action == "MOVE_S": self._move_steps(0, 1)
        elif action == "MOVE_W": self._move_steps(-1, 0)
        elif action == "EAT": self._eat_here()
        elif action == "ATTACK": self._attack_here()
        elif action == "MATE": self._try_reproduce()
        elif action == "BROADCAST_FOOD": self.world.broadcast(self.tribe_id, "food", (self.x, self.y))
        elif action == "BROADCAST_DANGER": self.world.broadcast(self.tribe_id, "danger", (self.x, self.y))
        elif action == "PICKUP": self._pickup_item()
        elif action == "USE_ITEM": self._use_item()
        elif action == "MOVE_TO_FOOD": self._move_to_resource("FOOD")
        elif action == "MOVE_TO_WATER": self._move_to_resource("WATER")
        elif action == "MOVE_TO_SHELTER": self._move_to_resource("SHELTER")
        elif action == "FLEE": self._flee_from_threat()
        elif action == "HUNT": self._hunt_prey()
        elif action == "EXPLORE": self._explore_area()
        elif action == "REST": self._rest_and_recover()
        
        self.last_action = action

    def _move_to_resource(self, resource_type):
        """Move toward specified resource type"""
        resource = self._find_nearest_resource(resource_type)
        if resource:
            dx = sign(resource.x - self.x)
            dy = sign(resource.y - self.y)
            self._move_steps(dx, dy)
            self.target_pos = (resource.x, resource.y)

    def _flee_from_threat(self):
        """Flee from the nearest threat"""
        threat = self._find_nearest_threat()
        if threat:
            # Move in opposite direction from threat
            dx = sign(self.x - threat.x)
            dy = sign(self.y - threat.y)
            self._move_steps(dx, dy)
            
            # Also try to find shelter
            shelter = self._find_nearest_resource("SHELTER")
            if shelter and manhattan((self.x, self.y), (shelter.x, shelter.y)) < 3:
                self._move_steps(sign(shelter.x - self.x), sign(shelter.y - self.y))

    def _hunt_prey(self):
        """Hunt for prey (rabbits)"""
        if self.world is None:
            return
        nearest_prey = None
        best_dist = float('inf')
        for e in self.world.entities:
            if isinstance(e, Rabbit):
                dist = manhattan((self.x, self.y), (e.x, e.y))
                if dist < best_dist and dist < 8:  # Only hunt nearby prey
                    best_dist = dist
                    nearest_prey = e
        
        if nearest_prey:
            dx = sign(nearest_prey.x - self.x)
            dy = sign(nearest_prey.y - self.y)
            self._move_steps(dx, dy)

    def _explore_area(self):
        """Explore unvisited areas"""
        # Simple exploration - move in random directions but with some persistence
        if random.random() < 0.3:
            dx, dy = random.choice([(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)])
            self._move_steps(dx, dy)
        else:
            # Continue in current direction with some variation
            if self.last_action and "MOVE" in self.last_action:
                self._move_steps(sign(self.x), sign(self.y))

    def _rest_and_recover(self):
        """Rest to recover energy (stay still)"""
        # Stay still to recover
        pass

    def _eat_here(self):
        if not self.world: return
        cell = list(self.world.grid[self.y][self.x])
        for e in cell:
            if isinstance(e, Water):
                self.thirst = 100.0
                self.energy = clamp(self.energy + 2.0, 0.0, 100.0)
                if not self.world.config["PERSISTENT_WATER"]:
                    self.world.remove_entity(e)
                return
        for e in cell:
            if isinstance(e, Nut):
                self.energy = clamp(self.energy + 35.0, 0.0, 100.0); self.world.remove_entity(e); return
            if isinstance(e, Rabbit):
                self.energy = clamp(self.energy + 40.0, 0.0, 100.0); self.thirst = clamp(self.thirst + 5.0, 0.0, 100.0); self.world.remove_entity(e); return
            if isinstance(e, Bird) and not e.is_flying:
                self.energy = clamp(self.energy + 30.0, 0.0, 100.0); self.world.remove_entity(e); return
            if isinstance(e, Tree) and e.has_fruit:
                self.energy = clamp(self.energy + 20.0, 0.0, 100.0); e.has_fruit = False; return
            if isinstance(e, Berries):
                energy_gained = e.pick()
                if energy_gained > 0:
                    self.energy = clamp(self.energy + energy_gained, 0.0, 100.0)
                    # Remove berries after picking
                    self.world.remove_entity(e)
                return
        if isinstance(self.held, Nut):
            self.energy = clamp(self.energy + 35.0, 0.0, 100.0); self.held = None

    def _attack_here(self):
        if not self.world: return
        targets = [e for e in self.world.grid[self.y][self.x] if e is not self]
        target = None
        for e in targets:
            if isinstance(e, Tiger): target = e; break
        if not target:
            for e in targets:
                if isinstance(e, Agent) and e.tribe_id != self.tribe_id: target = e; break
        if not target:
            for e in targets:
                if isinstance(e, Rabbit): target = e; break
        if target and hasattr(target, "health"):
            target.health -= self.strength
            if target.health <= 0 and target.world:
                if isinstance(target, Agent): GRAVEYARD.append({"age": target.age, "tribe": target.tribe_id})
                target.world.remove_entity(target)

    def _pickup_item(self):
        if not self.world or self.held is not None: return
        for e in list(self.world.grid[self.y][self.x]):
            if isinstance(e, (Rock, Nut)):
                self.held = e; self.world.remove_entity(e); return

    def _use_item(self):
        if not self.world or self.held is None: return
        if isinstance(self.held, Rock):
            smashed = False
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    if dx == 0 and dy == 0: continue
                    nx, ny = self.x + dx, self.y + dy
                    if not self.world.in_bounds(nx, ny): continue
                    cell = self.world.grid[ny][nx]
                    for e in cell:
                        if isinstance(e, HardNutTree):
                            self.world.add_entity(Nut(e.x, e.y)); smashed = True; break
                    if smashed: break
                    for e in cell:
                        if isinstance(e, (Tiger, Agent, Rabbit)) and e is not self and hasattr(e, "health"):
                            e.health -= (self.strength + 10)
                            if e.health <= 0 and e.world:
                                if isinstance(e, Agent): GRAVEYARD.append({"age": e.age, "tribe": e.tribe_id})
                                e.world.remove_entity(e)
                            smashed = True; break
                    if smashed: break
            if smashed and random.random() < 0.5: self.held = None
        elif isinstance(self.held, Nut):
            self.energy = clamp(self.energy + 35.0, 0.0, 100.0); self.held = None

    def _update_memory(self):
        if self.world is None:
            return
        self.memory = [(k, pos, ttl-1) for (k,pos,ttl) in self.memory if ttl > 1]
        w = self.world; eff_r = w.effective_vision(self.vision_range_base); visible = self.los_visible_cells(eff_r)
        seen_tigers, seen_food = [], []
        for (cx, cy) in visible:
            for e in w.grid[cy][cx]:
                if isinstance(e, Tiger): seen_tigers.append((cx, cy))
                elif isinstance(e, (Nut, Rabbit)) or (isinstance(e, Tree) and e.has_fruit): seen_food.append((cx, cy))
        if seen_tigers: self.memory.append(("tiger", random.choice(seen_tigers), 300))
        if seen_food: self.memory.append(("food", random.choice(seen_food), 300))
        self.memory = self.memory[-5:]

    def _try_reproduce(self):
        if self.world is None:
            return
        w = self.world
        if len(w.get_agents()) >= w.config["MAX_AGENTS"]: return
        g = w.config["GENETICS"]
        if self.energy < g["REPRO_ENERGY_THRESHOLD"] or self.repro_cooldown > 0: return
        cell = w.grid[self.y][self.x]
        mates = [a for a in cell if isinstance(a, Agent) and a is not self and a.energy >= g["REPRO_ENERGY_THRESHOLD"] and a.repro_cooldown <= 0]
        if not mates: return
        mate = max(mates, key=lambda a: a.energy)
        child_nn = NeuralNetwork.crossover(self.nn, mate.nn)
        nn_cfg = w.config["NN"]; child_nn.mutate(nn_cfg["MUTATION_RATE"], nn_cfg["MUTATION_MAG"])
        child_tribe = random.randint(0, len(TRIBE_PALETTE)-1) if random.random() < g["TRIBE_MUTATION_CHANCE"] else random.choice([self.tribe_id, mate.tribe_id])
        for dx, dy in random.sample([(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)], 9):
            nx, ny = self.x+dx, self.y+dy
            if w.in_bounds(nx, ny):
                child = Agent(nx, ny, nn=child_nn, tribe_id=child_tribe)
                child.energy = 65.0; child.thirst = 100.0
                w.add_entity(child); break
        self.energy = max(0.0, self.energy - g["REPRO_COST"]); mate.energy = max(0.0, mate.energy - g["REPRO_COST"])
        cd = g["REPRO_COOLDOWN"]; self.repro_cooldown = cd; mate.repro_cooldown = cd

    def _passive_repro_check(self):
        if self.world is None:
            return
        w = self.world; g = w.config["GENETICS"]
        if self.repro_cooldown > 0 or self.energy < g["REPRO_ENERGY_THRESHOLD"]: return
        if len(w.get_agents()) >= w.config["MAX_AGENTS"]: return
        cell = w.grid[self.y][self.x]
        mates = [a for a in cell if isinstance(a, Agent) and a is not self and a.repro_cooldown <= 0 and a.energy >= g["REPRO_ENERGY_THRESHOLD"]]
        if not mates: return
        if random.random() < g["PASSIVE_REPRO_CHANCE"]:
            self._try_reproduce()

    def draw(self, surface: pygame.Surface):
        if self.world is None:
            return
        rect = self.world.world_to_screen_rect(self.x, self.y)
        def fallback(surf, r):
            cx, cy = r.center; radius = int(min(r.width, r.height) * 0.35)
            pygame.draw.circle(surf, self.COLOR, (cx, cy), radius)
            ring_color = TRIBE_PALETTE[self.tribe_id % len(TRIBE_PALETTE)]
            pygame.draw.circle(surf, ring_color, (cx, cy), max(1, radius - 2), 2)
            if self.held is not None: pygame.draw.circle(surf, (230, 180, 90), (cx, cy), max(1, radius // 3))
        blit_sprite_or_shape(surface, rect, "agent", fallback)

# =========================
# Combat
# =========================
def resolve_combat(world: World):
    to_remove = set()
    for y in range(world.grid_height):
        for x in range(world.grid_width):
            cell = world.grid[y][x]
            if not cell: continue
            tigers = [e for e in cell if isinstance(e, Tiger)]
            preys = [e for e in cell if isinstance(e, (Agent, Rabbit))]
            if not tigers or not preys: continue
            for tiger in tigers:
                for prey in preys:
                    if hasattr(prey, "health"):
                        prey.health -= tiger.strength
                        if prey.health <= 0: to_remove.add(prey)
                    if hasattr(tiger, "health") and hasattr(prey, "strength"):
                        tiger.health -= prey.strength
                        if tiger.health <= 0: to_remove.add(tiger)
    for e in list(to_remove):
        if isinstance(e, Agent): GRAVEYARD.append({"age": e.age, "tribe": e.tribe_id})
        if e.world: e.world.remove_entity(e)

# =========================
# Drawing
# =========================
def draw_grid(surface: pygame.Surface, world: World):
    if not world.show_grid: return
    grid_w_px = int(world.cell_w * world.grid_width)
    for x in range(world.grid_width + 1):
        px = int(round(x * world.cell_w))
        pygame.draw.line(surface, GRID_COLOR, (px, 0), (px, world.screen_height))
    for y in range(world.grid_height + 1):
        py = int(round(y * world.cell_h))
        pygame.draw.line(surface, GRID_COLOR, (0, py), (grid_w_px, py))

def draw_world(surface: pygame.Surface, world: World):
    for entity in world.entities:
        entity.draw(surface)

def draw_day_night_overlay(surface: pygame.Surface, world: World):
    if world.is_day: return
    # Base darkness
    base = clamp(int(CONFIG["NIGHT_ALPHA_BASE"] * world.night_alpha_scale), CONFIG["NIGHT_ALPHA_MIN"], CONFIG["NIGHT_ALPHA_MAX"])
    overlay = pygame.Surface((world.screen_width - CONFIG["SIDEBAR_WIDTH"], world.screen_height), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, base))

    # Carve transparent "light halos" around creator and agents for visibility
    lights = [e for e in world.entities if isinstance(e, (Agent, Creator))]
    for e in lights:
        rect = world.world_to_screen_rect(e.x, e.y)
        cx, cy = rect.center
        radius = int(min(rect.width, rect.height) * 3.0)  # soft halo
        pygame.draw.circle(overlay, (0, 0, 0, 0), (cx, cy), radius)

    surface.blit(overlay, (0, 0))

def draw_sidebar(surface: pygame.Surface, world: World, fps_target: int, paused: bool):
    # Sidebar background
    sb_w = CONFIG["SIDEBAR_WIDTH"]
    panel = pygame.Surface((sb_w, world.screen_height), pygame.SRCALPHA)
    tint = {
        "Spring": (30, 110, 40, 210),
        "Summer": (20, 20, 20, 210),
        "Autumn": (110, 70, 25, 210),
        "Winter": (35, 55, 95, 210),
    }[world.season]
    panel.fill(tint)
    surface.blit(panel, (world.screen_width - sb_w, 0))

    font = pygame.font.SysFont(None, 18)
    font_title = pygame.font.SysFont(None, 22)

    # Stats
    stats = world.agent_stats()
    pop, cap = stats["count"], world.config["MAX_AGENTS"]
    day_len = world.config["DAY_DURATION"]
    day_phase = int((world.world_clock % day_len) / day_len * 100)
    dn = "Day" if world.is_day else "Night"

    # Resource counts
    trees = len(world.get_trees_with_fruit())
    waters = len(world.get_waters())
    rabbits = len(world.get_rabbits())
    tigers = len(world.get_tigers())

    # Bars helper
    def bar(x, y, w, h, val, maxval, color, label):
        pygame.draw.rect(surface, (30,30,30), (x, y, w, h), border_radius=3)
        fill_w = 0 if maxval <= 0 else int(w * clamp(val / maxval, 0.0, 1.0))
        pygame.draw.rect(surface, color, (x, y, fill_w, h), border_radius=3)
        txt = font.render(f"{label}: {val}", True, (235, 235, 235))
        surface.blit(txt, (x, y - 18))

    # Positioning in sidebar
    sx = world.screen_width - sb_w + 12
    y = 12
    surface.blit(font_title.render("Chimera Genesis", True, (240,240,240)), (sx, y)); y += 26
    surface.blit(font.render(f"Ticks: {world.world_clock} | {'PAUSED' if paused else 'RUNNING'}", True, (235,235,235)), (sx, y)); y += 20
    surface.blit(font.render(f"{dn} ({day_phase}%) | Season: {world.season}", True, (235,235,235)), (sx, y)); y += 20
    surface.blit(font.render(f"Pop: {pop}/{cap} | AvgLife: {world.avg_lifespan():.1f}", True, (235,235,235)), (sx, y)); y += 20
    surface.blit(font.render(f"Vision: {stats['avg_vision']:.1f} | Str: {stats['avg_strength']:.1f}", True, (235,235,235)), (sx, y)); y += 20
    surface.blit(font.render(f"FPS target: {fps_target}", True, (235,235,235)), (sx, y)); y += 24

    # Resource bars (Green element = Vegetation)
    max_norm = max(10, world.grid_width)  # loose normalization
    bar(sx, y, sb_w - 24, 12, trees, max_norm, (46, 204, 113), "Vegetation"); y += 26
    bar(sx, y, sb_w - 24, 12, waters, max_norm, (41, 128, 185), "Water"); y += 26
    bar(sx, y, sb_w - 24, 12, rabbits, max_norm, (155, 118, 83), "Rabbits"); y += 26
    bar(sx, y, sb_w - 24, 12, tigers, max(5, max_norm//2), (255, 100, 40), "Tigers"); y += 30

    # Toggles
    surface.blit(font.render(f"Spawns: {'ON' if world.random_spawns_enabled else 'OFF'} | Grid: {'ON' if world.show_grid else 'OFF'}", True, (235,235,235)), (sx, y)); y += 24
    # Controls (compact)
    controls = [
        "Arrows: Move",
        "T/N/W/R/B/O/H/A: Spawn",
        "-/=: Slow/Fast",
        "SPACE: Pause, .: Step",
        "G: Grid, F5: Spawns",
        "[ / ]: Night dim/bright",
        "ESC: Quit",
    ]
    for c in controls:
        surface.blit(font.render(c, True, (235,235,235)), (sx, y)); y += 18

# =========================
# Main
# =========================
def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Chimera Genesis — Easier + Sidebar")
    init_sprites()
    # Scale to grid cell size (left area only)
    cell_w = int((SCREEN_WIDTH - CONFIG["SIDEBAR_WIDTH"]) / GRID_WIDTH)
    cell_h = int(SCREEN_HEIGHT / GRID_HEIGHT)
    scale_sprites(cell_w, cell_h)

    world = World(CONFIG)
    world_clock = 0

    # Creator at center
    cx, cy = GRID_WIDTH // 2, GRID_HEIGHT // 2
    creator = Creator(cx, cy); world.add_entity(creator)

    # Seed world
    for _ in range(10): world.add_entity(Tree(random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1)))
    for _ in range(6): world.add_entity(Water(random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1)))
    for _ in range(4): world.add_entity(Rock(random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1)))
    for _ in range(3): world.add_entity(HardNutTree(random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1)))

    # Initial agents (random brains)
    vr = CONFIG["VISION_BASE"]; vision_cells = (2*vr+1)**2
    input_size = 3 + 2 + 4 + vision_cells + 4; hidden = CONFIG["NN"]["HIDDEN_SIZES"]; out = len(Agent.SMART_ACTIONS)
    a1 = Agent(max(0, cx - 2), cy, nn=NeuralNetwork(input_size, hidden, out))
    a2 = Agent(min(GRID_WIDTH - 1, cx + 2), cy, nn=NeuralNetwork(input_size, hidden, out))
    world.add_entity(a1); world.add_entity(a2)

    # Prey
    for _ in range(8): world.add_entity(Rabbit(random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1)))
    for _ in range(6): world.add_entity(Bird(random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1)))

    clock = pygame.time.Clock()
    running, paused, step_once = True, False, False
    fps_target = CONFIG["FPS"]

    while running:
        if not paused or step_once:
            world_clock += 1; world.ticks += 1; world.world_clock = world_clock
            world.update_environment(); world.seasonal_vegetation_tick()

        # Input
        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE: running = False

                dx = dy = 0
                if event.key == pygame.K_LEFT: dx = -1
                elif event.key == pygame.K_RIGHT: dx = 1
                elif event.key == pygame.K_UP: dy = -1
                elif event.key == pygame.K_DOWN: dy = 1
                if dx or dy: creator.move(dx, dy)

                # Spawns
                if event.key == pygame.K_t: world.add_entity(Tree(creator.x, creator.y))
                elif event.key == pygame.K_n: world.add_entity(HardNutTree(creator.x, creator.y))
                elif event.key == pygame.K_w: world.add_entity(Water(creator.x, creator.y))
                elif event.key == pygame.K_r: world.add_entity(Rabbit(creator.x, creator.y))
                elif event.key == pygame.K_b: world.add_entity(Bird(creator.x, creator.y))
                elif event.key == pygame.K_o: world.add_entity(Rock(creator.x, creator.y))
                elif event.key == pygame.K_h: world.add_entity(Tiger(creator.x, creator.y))
                elif event.key == pygame.K_a:
                    # Update input_size and out to match smart agents
                    vr = CONFIG["VISION_BASE"]; vision_cells = (2*vr+1)**2
                    input_size = 3 + 2 + 4 + vision_cells + 4; hidden = CONFIG["NN"]["HIDDEN_SIZES"]; out = len(Agent.SMART_ACTIONS)
                    world.add_entity(Agent(creator.x, creator.y, nn=NeuralNetwork(input_size, hidden, out)))

                # Speed / Pause / Step
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS): fps_target = max(5, fps_target - 5)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS): fps_target = min(120, fps_target + 5)
                elif event.key == pygame.K_SPACE: paused = not paused
                elif event.key == pygame.K_PERIOD and paused: step_once = True

                # Toggles
                elif event.key == pygame.K_g: world.show_grid = not world.show_grid
                elif event.key == pygame.K_F5: world.random_spawns_enabled = not world.random_spawns_enabled

                # Night brightness
                elif event.key == pygame.K_LEFTBRACKET:
                    world.night_alpha_scale = max(0.5, world.night_alpha_scale - 0.1)
                elif event.key == pygame.K_RIGHTBRACKET:
                    world.night_alpha_scale = min(2.0, world.night_alpha_scale + 0.1)

        # Clear signals and tick systems if running
        if not paused or step_once:
            world.signals.clear()
            world.random_spawn_tick()
            for entity in list(world.entities):
                upd = getattr(entity, "update", None)
                if callable(upd): upd()
            resolve_combat(world)

        # Draw world area (left)
        world_area_w = SCREEN_WIDTH - CONFIG["SIDEBAR_WIDTH"]
        pygame.draw.rect(screen, BACKGROUND_COLOR, (0, 0, world_area_w, SCREEN_HEIGHT))
        draw_grid(screen, world)
        draw_world(screen, world)
        draw_day_night_overlay(screen, world)

        # Draw sidebar (right)
        draw_sidebar(screen, world, fps_target, paused)

        pygame.display.flip()
        step_once = False
        clock.tick(fps_target)

    pygame.quit()

if __name__ == "__main__":
    main()