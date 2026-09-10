import random
import sys
import os
import time
import multiprocessing
import pygame
from pygame.locals import *
import numpy as np

from Genetics.populationclass import Population, BatchNet
from Genetics.birdnetclass import BirdNet

# Display settings
SCREENWIDTH = 288
SCREENHEIGHT = 512
PIPEGAPSIZE = 130  # Vertical gap between upper and lower pipe
PIPE_SPACING = 200  # Horizontal distance between pipe pairs
BASEY = SCREENHEIGHT * 0.79

# Pipe gaps: the gap's top edge is drawn uniformly from [GAP_Y_MIN, GAP_Y_MAX)
# and the lower pipe starts PIPEGAPSIZE below it.
GAP_Y_MIN = int(BASEY * 0.2)
GAP_Y_MAX = GAP_Y_MIN + int(BASEY * 0.6 - PIPEGAPSIZE)
PIPE_SPAWN_X = SCREENWIDTH + 10

# Training settings
RENDER_EVERY = 5
LIVE_GRAPH_INTERVAL = 2.0  # seconds between live graph redraws
# The training simulation is split across this many processes: the main
# process simulates (and renders) the first slice of birds, a pool the rest.
SIM_PROCESSES = max(1, os.cpu_count() // 2)

# How an instance's run ended, recorded for the diagnostic log.
CRASH_STOPPED, CRASH_CEILING, CRASH_FLOOR, CRASH_UPPER, CRASH_LOWER = range(5)
CRASH_LABELS = ('STOPPED', 'CEILING', 'FLOOR', 'UPPER_PIPE', 'LOWER_PIPE')

# Physics - tuned for proper flappy feel
COLLISION_MARGIN = 3  # Shrink the bird's AABB by this much on every side
GRAVITY = 0.5
FLAP_STRENGTH = -8
MAX_FALL_SPEED = 8
PIPE_SPEED = -3

# Game states
STATE_MENU = 'menu'
STATE_MODEL_SELECT = 'model_select'
STATE_TRAIN_SETTINGS = 'train_settings'
STATE_PLAY = 'play'
STATE_RUN_MODEL = 'run_model'
STATE_TRAIN = 'train'
STATE_SCREENSAVER = 'screensaver'

# Default training settings
DEFAULT_SETTINGS = {
    'population': 50,
    'mutation_rate': 0.1,
    'parent_fraction': 0.3,
    'hidden_structure': [4],  # List of hidden layer sizes
    'runs_per_bird': 3,  # Evaluate fitness over N runs
    'fitness_method': 'min',  # How to combine runs: 'avg', 'min', 'geo', 'harm'
    'render_skip': 5,  # Render every N frames (physics runs every frame)
    'headless': False,  # Disable rendering for maximum speed
}

FITNESS_METHODS = ['avg', 'min', 'geo', 'harm']
FITNESS_LABELS = {
    'avg': 'Average',
    'min': 'Minimum',
    'geo': 'Geometric',
    'harm': 'Harmonic',
}

SETTINGS_FILE = os.path.join(os.path.dirname(__file__), 'training_settings.json')


def load_training_settings():
    """Load persisted training settings or return defaults."""
    try:
        import json
        with open(SETTINGS_FILE, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return DEFAULT_SETTINGS.copy()


def save_training_settings(settings):
    """Persist training settings to file."""
    import json
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(settings, f, indent=2)

# Assets
IMAGES, SOUNDS, HITMASKS = {}, {}, {}
address_assets = 'assets/sprites/'
models_dir = 'models/'

# Cached image dimensions (set after load_assets())
PLAYER_WIDTH = 0
PLAYER_HEIGHT = 0
PIPE_WIDTH = 0
PIPE_HEIGHT = 0

# Persistent Rect objects for collision detection (avoids allocation in hot loop)
_player_rect = None
_pipe_rects = None

# Ensure models directory exists
os.makedirs(models_dir, exist_ok=True)

PLAYERS_LIST = (
    (address_assets + 'redbird-upflap.png', address_assets + 'redbird-midflap.png', address_assets + 'redbird-downflap.png'),
    (address_assets + 'bluebird-upflap.png', address_assets + 'bluebird-midflap.png', address_assets + 'bluebird-downflap.png'),
    (address_assets + 'yellowbird-upflap.png', address_assets + 'yellowbird-midflap.png', address_assets + 'yellowbird-downflap.png'),
)
BACKGROUNDS_LIST = (address_assets + 'background-day.png', address_assets + 'background-night.png')
PIPES_LIST = (address_assets + 'pipe-green.png', address_assets + 'pipe-red.png')


# Cache for scaled surface
_scale_cache = {'size': None, 'surface': None}

def scale_to_screen(surface, screen):
    """Scale game surface to fit current window size, with caching."""
    current_size = screen.get_size()

    # Only create new scaled surface if window size changed
    if _scale_cache['size'] != current_size:
        _scale_cache['size'] = current_size
        _scale_cache['surface'] = pygame.Surface(current_size)

    # Scale directly into cached surface
    pygame.transform.scale(surface, current_size, _scale_cache['surface'])
    return _scale_cache['surface']


def get_saved_models():
    """Return list of saved model files, sorted by modification time (newest first)."""
    if not os.path.exists(models_dir):
        return []
    files = [f for f in os.listdir(models_dir) if f.endswith('.npz')]
    # Sort by modification time, newest first
    files.sort(key=lambda f: os.path.getmtime(os.path.join(models_dir, f)), reverse=True)
    return [f[:-4] for f in files]


def save_model(bird, name, settings=None):
    """Save a bird's weights to file, optionally with training settings."""
    import json
    filepath = os.path.join(models_dir, f"{name}.npz")
    np.savez(filepath, *bird.tensors)
    print(f"Model saved to {filepath}")

    # Save companion settings file if provided
    if settings:
        settings_path = os.path.join(models_dir, f"{name}.json")
        with open(settings_path, 'w') as f:
            json.dump(settings, f, indent=2)


def load_model_settings(name):
    """Load training settings for a model, if available."""
    import json
    settings_path = os.path.join(models_dir, f"{name}.json")
    try:
        with open(settings_path, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def load_model(name):
    """Load weights into a new BirdNet, inferring structure from saved tensors."""
    filepath = os.path.join(models_dir, f"{name}.npz")
    data = np.load(filepath)
    tensors = [data[f'arr_{i}'] for i in range(len(data.files))]

    # Infer hidden structure from tensor shapes
    # tensor[i] has shape (next_layer_size, current_layer_size)
    hidden = [t.shape[0] for t in tensors[:-1]]

    bird = BirdNet(hidden_structure=hidden)
    bird.tensors = tensors
    bird.alloc_buffers()
    return bird


def load_assets():
    """Load all game assets."""
    # Number sprites
    IMAGES['numbers'] = tuple(
        pygame.image.load(address_assets + f'{i}.png').convert_alpha()
        for i in range(10)
    )
    IMAGES['message'] = pygame.image.load(address_assets + 'message.png').convert_alpha()
    IMAGES['base'] = pygame.image.load(address_assets + 'base.png').convert_alpha()
    IMAGES['dot'] = pygame.image.load(address_assets + 'dot.png').convert_alpha()
    IMAGES['bird_dot'] = pygame.image.load(address_assets + 'bird_dot.png').convert_alpha()
    IMAGES['gameover'] = pygame.image.load(address_assets + 'gameover.png').convert_alpha()


def load_random_sprites():
    """Load random background, pipe, and player sprites."""
    IMAGES['background'] = pygame.image.load(random.choice(BACKGROUNDS_LIST)).convert()
    pipe_img = pygame.image.load(random.choice(PIPES_LIST)).convert_alpha()
    IMAGES['pipe'] = (pygame.transform.rotate(pipe_img, 180), pipe_img)
    player_set = random.choice(PLAYERS_LIST)
    IMAGES['player'] = tuple(pygame.image.load(p).convert_alpha() for p in player_set)

    HITMASKS['pipe'] = (getHitmask(IMAGES['pipe'][0]), getHitmask(IMAGES['pipe'][1]))
    HITMASKS['player'] = tuple(getHitmask(img) for img in IMAGES['player'])


def draw_text(surface, text, x, y, font, color=(255, 255, 255), center=False):
    """Draw text on surface."""
    rendered = font.render(text, True, color)
    if center:
        x = x - rendered.get_width() // 2
    surface.blit(rendered, (x, y))


def main_menu(screen, game_surface, font, font_large):
    """Main menu screen."""
    options = ['PLAY GAME', 'RUN MODEL', 'TRAIN', 'SCREENSAVER', 'EXIT']
    selected = 0
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == KEYDOWN:
                if event.key == K_UP:
                    selected = (selected - 1) % len(options)
                elif event.key == K_DOWN:
                    selected = (selected + 1) % len(options)
                elif event.key == K_RETURN:
                    if options[selected] == 'PLAY GAME':
                        return STATE_PLAY, None
                    elif options[selected] == 'RUN MODEL':
                        return STATE_MODEL_SELECT, 'run'
                    elif options[selected] == 'TRAIN':
                        return STATE_MODEL_SELECT, 'train'
                    elif options[selected] == 'SCREENSAVER':
                        return STATE_SCREENSAVER, None
                    elif options[selected] == 'EXIT':
                        pygame.quit()
                        sys.exit()
                elif event.key == K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # Draw menu
        game_surface.blit(IMAGES['background'], (0, 0))
        game_surface.blit(IMAGES['base'], (0, BASEY))

        # Title
        draw_text(game_surface, 'FLAPPY BIRD', SCREENWIDTH // 2, 80, font_large, (255, 255, 255), center=True)
        draw_text(game_surface, 'ML', SCREENWIDTH // 2, 120, font_large, (255, 200, 0), center=True)

        # Menu options
        for i, option in enumerate(options):
            color = (255, 255, 0) if i == selected else (255, 255, 255)
            prefix = '> ' if i == selected else '  '
            draw_text(game_surface, prefix + option, SCREENWIDTH // 2, 200 + i * 40, font, color, center=True)

        # Scale and display
        screen.blit(scale_to_screen(game_surface, screen), (0, 0))
        pygame.display.update()
        clock.tick(60)


def delete_model(name):
    """Delete a saved model and its settings."""
    filepath = os.path.join(models_dir, f"{name}.npz")
    settings_path = os.path.join(models_dir, f"{name}.json")
    if os.path.exists(filepath):
        os.remove(filepath)
    if os.path.exists(settings_path):
        os.remove(settings_path)


def model_select_menu(screen, game_surface, font, font_large, mode):
    """Model selection submenu."""
    models = get_saved_models()
    options = ['NEW (random weights)'] + models + ['BACK']
    selected = 0
    clock = pygame.time.Clock()

    title = 'SELECT MODEL TO RUN' if mode == 'run' else 'SELECT STARTING WEIGHTS'

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == KEYDOWN:
                if event.key == K_UP:
                    selected = (selected - 1) % len(options)
                elif event.key == K_DOWN:
                    selected = (selected + 1) % len(options)
                elif event.key == K_RETURN:
                    if options[selected] == 'BACK':
                        return STATE_MENU, None
                    elif options[selected] == 'NEW (random weights)':
                        if mode == 'run':
                            return STATE_RUN_MODEL, None
                        else:
                            return STATE_TRAIN_SETTINGS, None
                    else:
                        if mode == 'run':
                            return STATE_RUN_MODEL, options[selected]
                        else:
                            return STATE_TRAIN_SETTINGS, options[selected]
                elif event.key == K_ESCAPE:
                    return STATE_MENU, None
                elif event.key == K_d or event.key == K_DELETE or event.key == K_BACKSPACE:
                    # Delete selected model (not NEW or BACK)
                    if options[selected] not in ['NEW (random weights)', 'BACK']:
                        delete_model(options[selected])
                        # Refresh list
                        models = get_saved_models()
                        options = ['NEW (random weights)'] + models + ['BACK']
                        selected = min(selected, len(options) - 1)

        # Draw
        game_surface.blit(IMAGES['background'], (0, 0))
        game_surface.blit(IMAGES['base'], (0, BASEY))

        draw_text(game_surface, title, SCREENWIDTH // 2, 60, font, (255, 255, 255), center=True)

        # Scrollable list (show max 8 items)
        start_idx = max(0, selected - 4)
        end_idx = min(len(options), start_idx + 8)

        for i, idx in enumerate(range(start_idx, end_idx)):
            option = options[idx]
            color = (255, 255, 0) if idx == selected else (255, 255, 255)
            prefix = '> ' if idx == selected else '  '
            draw_text(game_surface, prefix + option[:20], SCREENWIDTH // 2, 120 + i * 35, font, color, center=True)

        # Show settings for selected model
        if options[selected] not in ['NEW (random weights)', 'BACK']:
            model_settings = load_model_settings(options[selected])
            if model_settings:
                struct = model_settings.get('hidden_structure', [4])
                struct_str = '-'.join(str(s) for s in struct)
                fitness = FITNESS_LABELS.get(model_settings.get('fitness_method', '?'), '?')
                info1 = f"Net: 5-{struct_str}-1 | Pop: {model_settings.get('population', '?')}"
                info2 = f"Mut: {model_settings.get('mutation_rate', '?')} | Fitness: {fitness}"
                draw_text(game_surface, info1, SCREENWIDTH // 2, SCREENHEIGHT - 95, font, (180, 180, 180), center=True)
                draw_text(game_surface, info2, SCREENWIDTH // 2, SCREENHEIGHT - 75, font, (180, 180, 180), center=True)
            else:
                draw_text(game_surface, '(no settings saved)', SCREENWIDTH // 2, SCREENHEIGHT - 85, font, (120, 120, 120), center=True)
            draw_text(game_surface, '[D] Delete', SCREENWIDTH // 2, SCREENHEIGHT - 50, font, (200, 100, 100), center=True)

        screen.blit(scale_to_screen(game_surface, screen), (0, 0))
        pygame.display.update()
        clock.tick(60)


def name_model_screen(screen, game_surface, font, font_large, default_name="", graph_surface=None):
    """Screen to input a name for the model, optionally with graph background.
    Returns None if user chooses to skip saving."""
    name = default_name
    clock = pygame.time.Clock()

    # Scale graph to fit screen if provided
    scaled_graph = None
    overlay = None
    if graph_surface:
        screen_w, screen_h = screen.get_size()
        scaled_graph = pygame.transform.smoothscale(graph_surface, (screen_w, screen_h))
        # Create overlay once to avoid memory leak from recreating every frame
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == KEYDOWN:
                if event.key == K_RETURN:
                    return name if name else default_name
                elif event.key == K_ESCAPE:
                    return None  # Skip saving
                elif event.key == K_BACKSPACE:
                    name = name[:-1]
                elif event.unicode.isalnum() or event.unicode in '-_':
                    if len(name) < 30:
                        name += event.unicode

        # Draw
        if scaled_graph:
            # Draw graph as full-screen background
            screen.blit(scaled_graph, (0, 0))
            # Semi-transparent overlay for text readability (reuse surface)
            overlay.fill((0, 0, 0, 180))
            screen.blit(overlay, (0, 0))
            # Draw text directly on screen
            screen_w, screen_h = screen.get_size()
            draw_text(screen, 'SAVE MODEL', screen_w // 2, screen_h // 2 - 60, font_large, (255, 255, 255), center=True)
            draw_text(screen, 'Enter name:', screen_w // 2, screen_h // 2 - 10, font, (200, 200, 200), center=True)
            display_name = name + '_' if len(name) < 30 else name
            draw_text(screen, display_name, screen_w // 2, screen_h // 2 + 30, font, (255, 255, 0), center=True)
            draw_text(screen, 'ENTER to save | ESC to skip', screen_w // 2, screen_h // 2 + 80, font, (150, 150, 150), center=True)
        else:
            # Fallback to game surface background
            game_surface.blit(IMAGES['background'], (0, 0))
            game_surface.blit(IMAGES['base'], (0, BASEY))
            draw_text(game_surface, 'SAVE MODEL', SCREENWIDTH // 2, 80, font_large, (255, 255, 255), center=True)
            draw_text(game_surface, 'Enter name:', SCREENWIDTH // 2, 150, font, (200, 200, 200), center=True)
            display_name = name + '_' if len(name) < 30 else name
            draw_text(game_surface, display_name, SCREENWIDTH // 2, 190, font, (255, 255, 0), center=True)
            draw_text(game_surface, 'ENTER to save | ESC to skip', SCREENWIDTH // 2, 250, font, (150, 150, 150), center=True)
            screen.blit(scale_to_screen(game_surface, screen), (0, 0))

        pygame.display.update()
        clock.tick(60)


def train_settings_menu(screen, game_surface, font, font_large, model_name=None):
    """Training parameters menu with text input support."""
    # Load persisted settings
    saved = load_training_settings()
    settings = {
        'population': str(saved.get('population', 50)),
        'mutation_rate': str(saved.get('mutation_rate', 0.1)),
        'parent_fraction': str(saved.get('parent_fraction', 0.3)),
        'hidden_structure': saved.get('hidden_structure', [4]),
        'runs_per_bird': str(saved.get('runs_per_bird', 3)),
        'fitness_method': saved.get('fitness_method', 'min'),
        'render_skip': str(saved.get('render_skip', 5)),
        'headless': saved.get('headless', False),
    }

    # If loading a model, infer structure from it and lock it
    structure_locked = False
    if model_name:
        try:
            loaded_model = load_model(model_name)
            # Infer hidden structure from tensors (exclude input and output layers)
            inferred_structure = [t.shape[0] for t in loaded_model.tensors[:-1]]
            settings['hidden_structure'] = inferred_structure
            structure_locked = True
        except Exception:
            pass  # Fall back to editable structure if load fails

    # Menu items: (key, label, type)
    # type: 'int_slider', 'float_slider', 'text', 'text_int', 'structure', 'selector'
    items = [
        ('population', 'Population', 'text_int'),
        ('mutation_rate', 'Mutation Rate', 'text'),
        ('parent_fraction', 'Parent %', 'text'),
        ('hidden_structure', 'Network', 'structure'),
        ('runs_per_bird', 'Runs/Bird', 'text_int'),
        ('fitness_method', 'Fitness', 'selector', FITNESS_METHODS),
        ('render_skip', 'Render Skip', 'text_int'),
        ('headless', 'Headless', 'toggle'),
    ]

    # Hints for each setting
    hints = {
        'population': 'More = diverse gene pool, slower',
        'mutation_rate': 'Higher = explore more, lower = refine',
        'parent_fraction': 'Higher = keep more, lower = selective',
        'hidden_structure': 'More nodes = smarter but harder to train',
        'runs_per_bird': 'More = reliable fitness, slower',
        'fitness_method': 'min=consistent, avg=overall, geo/harm=balanced',
        'render_skip': 'Higher = faster training (visuals only, physics unchanged)',
        'headless': 'No visuals = 10-50x faster (status printed to console)',
    }

    selected = 0
    editing_text = False
    editing_structure = False
    structure_cursor = 0  # Which layer we're editing
    clock = pygame.time.Clock()

    total_items = len(items) + 1  # +1 for START

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()

            if event.type == KEYDOWN:
                if editing_text:
                    # Text input mode
                    item = items[selected]
                    key = item[0]
                    if event.key == K_RETURN or event.key == K_ESCAPE:
                        editing_text = False
                    elif event.key == K_BACKSPACE:
                        settings[key] = settings[key][:-1]
                    elif item[2] == 'text_int' and event.unicode in '0123456789':
                        settings[key] += event.unicode
                    elif item[2] == 'text' and event.unicode in '0123456789.':
                        settings[key] += event.unicode

                elif editing_structure:
                    # Structure editing mode
                    struct = settings['hidden_structure']
                    if event.key == K_ESCAPE or event.key == K_RETURN:
                        editing_structure = False
                    elif event.key == K_LEFT:
                        structure_cursor = max(0, structure_cursor - 1)
                    elif event.key == K_RIGHT:
                        structure_cursor = min(len(struct), structure_cursor + 1)
                    elif event.key == K_UP:
                        if structure_cursor < len(struct):
                            struct[structure_cursor] = min(64, struct[structure_cursor] + 1)
                    elif event.key == K_DOWN:
                        if structure_cursor < len(struct):
                            struct[structure_cursor] = max(1, struct[structure_cursor] - 1)
                    elif event.key == K_a:  # Add layer
                        if len(struct) < 5:
                            struct.insert(structure_cursor, 4)
                    elif event.key == K_d or event.key == K_DELETE:  # Delete layer
                        if len(struct) > 1 and structure_cursor < len(struct):
                            struct.pop(structure_cursor)
                            structure_cursor = min(structure_cursor, len(struct) - 1)

                else:
                    # Normal navigation
                    if event.key == K_UP:
                        selected = (selected - 1) % total_items
                    elif event.key == K_DOWN:
                        selected = (selected + 1) % total_items
                    elif event.key == K_RETURN:
                        if selected == len(items):  # START
                            # Convert text inputs to proper types
                            try:
                                settings['mutation_rate'] = float(settings['mutation_rate'])
                            except ValueError:
                                settings['mutation_rate'] = 0.1
                            try:
                                settings['parent_fraction'] = max(0.01, min(0.99, float(settings['parent_fraction'])))
                            except ValueError:
                                settings['parent_fraction'] = 0.3
                            try:
                                settings['population'] = max(10, int(settings['population']))
                            except ValueError:
                                settings['population'] = 50
                            try:
                                settings['runs_per_bird'] = max(1, int(settings['runs_per_bird']))
                            except ValueError:
                                settings['runs_per_bird'] = 3
                            try:
                                settings['render_skip'] = max(1, int(settings['render_skip']))
                            except ValueError:
                                settings['render_skip'] = 5
                            # Save settings for next time
                            save_training_settings(settings)
                            return STATE_TRAIN, settings
                        elif items[selected][2] in ('text', 'text_int'):
                            editing_text = True
                        elif items[selected][2] == 'structure' and not structure_locked:
                            editing_structure = True
                            structure_cursor = 0
                    elif event.key == K_LEFT and selected < len(items):
                        item = items[selected]
                        if item[2] == 'int_slider':
                            settings[item[0]] = max(item[3], settings[item[0]] - item[5])
                        elif item[2] == 'float_slider':
                            settings[item[0]] = max(item[3], round(settings[item[0]] - item[5], 2))
                        elif item[2] == 'selector':
                            options = item[3]
                            idx = options.index(settings[item[0]])
                            settings[item[0]] = options[(idx - 1) % len(options)]
                        elif item[2] == 'toggle':
                            settings[item[0]] = not settings[item[0]]
                    elif event.key == K_RIGHT and selected < len(items):
                        item = items[selected]
                        if item[2] == 'int_slider':
                            settings[item[0]] = min(item[4], settings[item[0]] + item[5])
                        elif item[2] == 'float_slider':
                            settings[item[0]] = min(item[4], round(settings[item[0]] + item[5], 2))
                        elif item[2] == 'selector':
                            options = item[3]
                            idx = options.index(settings[item[0]])
                            settings[item[0]] = options[(idx + 1) % len(options)]
                        elif item[2] == 'toggle':
                            settings[item[0]] = not settings[item[0]]
                    elif event.key == K_ESCAPE:
                        return STATE_MENU, None

        # Draw
        game_surface.blit(IMAGES['background'], (0, 0))
        game_surface.blit(IMAGES['base'], (0, BASEY))

        draw_text(game_surface, 'TRAINING SETTINGS', SCREENWIDTH // 2, 40, font, (255, 255, 255), center=True)

        y_pos = 80
        for i, item in enumerate(items):
            key, label, item_type = item[0], item[1], item[2]
            is_selected = (i == selected)
            color = (255, 255, 0) if is_selected else (255, 255, 255)
            prefix = '> ' if is_selected else '  '

            if item_type == 'structure':
                struct = settings['hidden_structure']
                struct_str = '5-' + '-'.join(str(s) for s in struct) + '-1'
                if structure_locked:
                    # Show locked structure (from loaded model)
                    locked_color = (120, 120, 120) if not is_selected else (180, 180, 100)
                    draw_text(game_surface, f'{prefix}{label}: {struct_str} (locked)', SCREENWIDTH // 2, y_pos, font, locked_color, center=True)
                elif editing_structure and is_selected:
                    # Show editable structure
                    struct_str = '3-['
                    for j, s in enumerate(struct):
                        if j == structure_cursor:
                            struct_str += f'[{s}]'
                        else:
                            struct_str += str(s)
                        if j < len(struct) - 1:
                            struct_str += '-'
                    struct_str += ']-1'
                    draw_text(game_surface, f'{prefix}{label}: {struct_str}', SCREENWIDTH // 2, y_pos, font, (100, 255, 100), center=True)
                    draw_text(game_surface, 'UP/DOWN:size A:add D:del', SCREENWIDTH // 2, y_pos + 18, font, (150, 150, 150), center=True)
                    y_pos += 20
                else:
                    draw_text(game_surface, f'{prefix}{label}: {struct_str}', SCREENWIDTH // 2, y_pos, font, color, center=True)

            elif item_type in ('text', 'text_int'):
                val = settings[key]
                if editing_text and is_selected:
                    draw_text(game_surface, f'{prefix}{label}: {val}_', SCREENWIDTH // 2, y_pos, font, (100, 255, 100), center=True)
                else:
                    draw_text(game_surface, f'{prefix}{label}: {val}', SCREENWIDTH // 2, y_pos, font, color, center=True)

            elif item_type == 'selector':
                val = settings[key]
                display_val = FITNESS_LABELS.get(val, val)
                draw_text(game_surface, f'{prefix}{label}: < {display_val} >', SCREENWIDTH // 2, y_pos, font, color, center=True)

            elif item_type == 'toggle':
                val = settings[key]
                display_val = 'ON' if val else 'OFF'
                toggle_color = (100, 255, 100) if val else color
                draw_text(game_surface, f'{prefix}{label}: < {display_val} >', SCREENWIDTH // 2, y_pos, font, toggle_color if is_selected else color, center=True)

            else:  # sliders
                val = settings[key]
                if isinstance(val, float):
                    val_str = f'{val:.2f}'
                else:
                    val_str = str(int(val))
                draw_text(game_surface, f'{prefix}{label}: {val_str}', SCREENWIDTH // 2, y_pos, font, color, center=True)

            y_pos += 35

        # Controls hint
        if not editing_text and not editing_structure:
            draw_text(game_surface, 'ENTER:edit  LEFT/RIGHT:adjust', SCREENWIDTH // 2, y_pos, font, (150, 150, 150), center=True)
        y_pos += 25

        # START button
        start_selected = (selected == len(items))
        start_color = (255, 255, 0) if start_selected else (255, 255, 255)
        start_prefix = '> ' if start_selected else '  '
        draw_text(game_surface, f'{start_prefix}START TRAINING', SCREENWIDTH // 2, y_pos + 10, font, start_color, center=True)

        # Setting-specific hint at bottom
        if selected < len(items):
            hint_key = items[selected][0]
            hint_text = hints.get(hint_key, '')
            draw_text(game_surface, hint_text, SCREENWIDTH // 2, SCREENHEIGHT - 35, font, (180, 180, 120), center=True)

        screen.blit(scale_to_screen(game_surface, screen), (0, 0))
        pygame.display.update()
        clock.tick(60)


def play_game(screen, game_surface, font):
    """Manual play mode - single player controlled bird."""
    load_random_sprites()

    bird_x = SCREENWIDTH * 0.2
    bird_y = SCREENHEIGHT / 2
    bird_vel_y = 0

    basex = 0
    baseShift = IMAGES['base'].get_width() - SCREENWIDTH

    # Pipes
    newPipe1 = getRandomPipe()
    newPipe2 = getRandomPipe()
    upperPipes = [
        {'x': SCREENWIDTH + 200, 'y': newPipe1[0]['y']},
        {'x': SCREENWIDTH + 200 + PIPE_SPACING, 'y': newPipe2[0]['y']},
    ]
    lowerPipes = [
        {'x': SCREENWIDTH + 200, 'y': newPipe1[1]['y']},
        {'x': SCREENWIDTH + 200 + PIPE_SPACING, 'y': newPipe2[1]['y']},
    ]

    score = 0
    clock = pygame.time.Clock()

    while True:
        flap = False
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    return STATE_MENU
                if event.key == K_SPACE or event.key == K_UP:
                    flap = True

        # Flap
        if flap and bird_y > 0:
            bird_vel_y = FLAP_STRENGTH

        # Gravity
        if bird_vel_y < MAX_FALL_SPEED:
            bird_vel_y += GRAVITY
        bird_y += bird_vel_y

        # Move pipes
        for uPipe, lPipe in zip(upperPipes, lowerPipes):
            uPipe['x'] += PIPE_SPEED
            lPipe['x'] += PIPE_SPEED

        # Add new pipe when last pipe has moved onto screen enough
        if upperPipes[-1]['x'] < SCREENWIDTH - PIPE_SPACING:
            newPipe = getRandomPipe()
            upperPipes.append(newPipe[0])
            lowerPipes.append(newPipe[1])

        # Remove off-screen pipe
        if upperPipes[0]['x'] < -PIPE_WIDTH:
            upperPipes.pop(0)
            lowerPipes.pop(0)

        # Check score
        playerMidPos = bird_x + PLAYER_WIDTH / 2
        for pipe in upperPipes:
            pipeMidPos = pipe['x'] + PIPE_WIDTH / 2
            if pipeMidPos <= playerMidPos < pipeMidPos + 4:
                score += 1

        # Check crash
        crash = checkCrash({'x': bird_x, 'y': bird_y, 'index': 0}, upperPipes, lowerPipes)
        if crash[0]:
            return STATE_MENU

        # Draw
        basex = -((-basex + 4) % baseShift)
        game_surface.blit(IMAGES['background'], (0, 0))

        for uPipe, lPipe in zip(upperPipes, lowerPipes):
            game_surface.blit(IMAGES['pipe'][0], (uPipe['x'], uPipe['y']))
            game_surface.blit(IMAGES['pipe'][1], (lPipe['x'], lPipe['y']))

        game_surface.blit(IMAGES['base'], (basex, BASEY))
        game_surface.blit(IMAGES['player'][1], (bird_x, bird_y))
        showScore(game_surface, score)

        draw_text(game_surface, 'ESC: Menu', 5, 5, font, (255, 255, 255))

        screen.blit(scale_to_screen(game_surface, screen), (0, 0))
        pygame.display.flip()
        clock.tick_busy_loop(60)


def screensaver_mode(screen, font):
    """Screensaver mode - wide screen view of AI bird playing forever."""
    load_random_sprites()

    # Calculate game dimensions to match display aspect ratio
    display_w, display_h = pygame.display.get_desktop_sizes()[0]
    aspect_ratio = display_w / display_h
    RENDER_SCALE = 2
    WIDE_HEIGHT = SCREENHEIGHT * RENDER_SCALE
    WIDE_WIDTH = int(WIDE_HEIGHT * aspect_ratio)

    # Go fullscreen at render resolution; SDL upscales on the GPU with vsync
    screen = pygame.display.set_mode(
        (WIDE_WIDTH, WIDE_HEIGHT), pygame.FULLSCREEN | pygame.SCALED, vsync=1
    )

    # Create game surface
    wide_surface = pygame.Surface((WIDE_WIDTH, WIDE_HEIGHT)).convert()

    # Pre-scale all sprites for high-res rendering (with convert for speed)
    bg_img_hr = pygame.transform.smoothscale(IMAGES['background'],
        (IMAGES['background'].get_width() * RENDER_SCALE, IMAGES['background'].get_height() * RENDER_SCALE)).convert()
    base_img_hr = pygame.transform.smoothscale(IMAGES['base'],
        (IMAGES['base'].get_width() * RENDER_SCALE, IMAGES['base'].get_height() * RENDER_SCALE)).convert()
    pipe_upper_hr = pygame.transform.smoothscale(IMAGES['pipe'][0],
        (IMAGES['pipe'][0].get_width() * RENDER_SCALE, IMAGES['pipe'][0].get_height() * RENDER_SCALE)).convert_alpha()
    pipe_lower_hr = pygame.transform.smoothscale(IMAGES['pipe'][1],
        (IMAGES['pipe'][1].get_width() * RENDER_SCALE, IMAGES['pipe'][1].get_height() * RENDER_SCALE)).convert_alpha()
    player_img_hr = pygame.transform.smoothscale(IMAGES['player'][1],
        (IMAGES['player'][1].get_width() * RENDER_SCALE, IMAGES['player'][1].get_height() * RENDER_SCALE)).convert_alpha()

    # Pre-render tiled background (static, never changes)
    bg_width_hr = bg_img_hr.get_width()
    tiled_bg = pygame.Surface((WIDE_WIDTH, WIDE_HEIGHT)).convert()
    for x in range(0, WIDE_WIDTH, bg_width_hr):
        tiled_bg.blit(bg_img_hr, (x, 0))

    # Slow down game speed for relaxing screensaver effect (0.5 = half speed)
    SPEED_FACTOR = 0.4

    # Try to load 45kGOLD model, fall back to first available or random
    models = get_saved_models()
    model_name = None
    for m in models:
        if '45k' in m.lower() or 'gold' in m.lower():
            model_name = m
            break
    if not model_name and models:
        model_name = models[0]

    if model_name:
        bird = load_model(model_name)
    else:
        bird = BirdNet()

    # Bird position (20% from left of wide screen) - in original coordinates
    bird.x = (WIDE_WIDTH * 0.2) / RENDER_SCALE
    bird.y = SCREENHEIGHT / 2
    bird.birdVelY = 0

    # Base scrolling (in original coordinates)
    base_width = IMAGES['base'].get_width()
    basex = 0

    # Scaled constants
    BASEY_HR = BASEY * RENDER_SCALE
    PIPE_WIDTH_HR = PIPE_WIDTH * RENDER_SCALE
    PLAYER_WIDTH_HR = PLAYER_WIDTH * RENDER_SCALE

    # Initialize pipes across the wide screen (in original coordinates)
    upperPipes = []
    lowerPipes = []
    # Calculate width in original coordinates
    GAME_WIDTH = WIDE_WIDTH // RENDER_SCALE
    # Calculate how many pipes we need based on screen width
    num_initial_pipes = (GAME_WIDTH // PIPE_SPACING) + 3
    # Start first pipe just ahead of the bird so pipes are visible immediately
    pipe_start_x = int(bird.x) + 100
    for i in range(num_initial_pipes):
        newPipe = getRandomPipe()
        upperPipes.append({'x': pipe_start_x + i * PIPE_SPACING, 'y': newPipe[0]['y']})
        lowerPipes.append({'x': pipe_start_x + i * PIPE_SPACING, 'y': newPipe[1]['y']})

    score = 0
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    # Restore windowed mode before returning
                    pygame.display.set_mode((SCREENWIDTH * 2, SCREENHEIGHT * 2), pygame.RESIZABLE)
                    return STATE_MENU
            if event.type == MOUSEBUTTONDOWN:
                # Restore windowed mode before returning
                pygame.display.set_mode((SCREENWIDTH * 2, SCREENHEIGHT * 2), pygame.RESIZABLE)
                return STATE_MENU

        # AI decision - both pipes visible
        # Find first pipe ahead of bird
        pipe_idx = 0
        for i, pipe in enumerate(upperPipes):
            if pipe['x'] + PIPE_WIDTH > bird.x:
                pipe_idx = i
                break

        pipe1_x = upperPipes[pipe_idx]['x']
        pipe1_gap_y = lowerPipes[pipe_idx]['y']
        dx1 = (pipe1_x + 20) - (bird.x + 12)
        dy1 = (bird.y + 12) - (pipe1_gap_y - 50)

        if pipe_idx + 1 < len(upperPipes):
            pipe2_x = upperPipes[pipe_idx + 1]['x']
            pipe2_gap_y = lowerPipes[pipe_idx + 1]['y']
        else:
            pipe2_x = pipe1_x + PIPE_SPACING
            pipe2_gap_y = pipe1_gap_y

        dx2 = (pipe2_x + 20) - (bird.x + 12)
        dy2 = (bird.y + 12) - (pipe2_gap_y - 50)

        bird.set_input(dx1, dy1, dx2, dy2, bird.birdVelY)
        if bird.fly_up() and bird.y > 0:
            bird.birdVelY = FLAP_STRENGTH * SPEED_FACTOR

        # Physics (scaled for slow-mo screensaver effect)
        if bird.birdVelY < MAX_FALL_SPEED * SPEED_FACTOR:
            bird.birdVelY += GRAVITY * SPEED_FACTOR
        bird.y += bird.birdVelY

        # Move pipes (scaled for slow-mo)
        for uPipe, lPipe in zip(upperPipes, lowerPipes):
            uPipe['x'] += PIPE_SPEED * SPEED_FACTOR
            lPipe['x'] += PIPE_SPEED * SPEED_FACTOR

        # Add new pipes on the right (spawn earlier for wide screen)
        if upperPipes[-1]['x'] < GAME_WIDTH:
            newPipe = getRandomPipe()
            new_x = upperPipes[-1]['x'] + PIPE_SPACING
            upperPipes.append({'x': new_x, 'y': newPipe[0]['y']})
            lowerPipes.append({'x': new_x, 'y': newPipe[1]['y']})

        # Remove pipes that have gone off the left side
        while upperPipes and upperPipes[0]['x'] < -PIPE_WIDTH:
            upperPipes.pop(0)
            lowerPipes.pop(0)

        # Score
        playerMidPos = bird.x + PLAYER_WIDTH / 2
        for pipe in upperPipes:
            pipeMidPos = pipe['x'] + PIPE_WIDTH / 2
            if pipeMidPos <= playerMidPos < pipeMidPos + 4:
                score += 1

        # Crash detection - reset bird if crashed (screensaver never ends)
        crash = checkCrash({'x': bird.x, 'y': bird.y, 'index': 0}, upperPipes, lowerPipes)
        if crash[0]:
            # Reset bird position instead of exiting
            bird.y = SCREENHEIGHT / 2
            bird.birdVelY = 0

        # Draw pre-rendered tiled background
        wide_surface.blit(tiled_bg, (0, 0))

        # Draw pipes (scale coordinates to high-res)
        for uPipe, lPipe in zip(upperPipes, lowerPipes):
            wide_surface.blit(pipe_upper_hr, (int(uPipe['x'] * RENDER_SCALE), int(uPipe['y'] * RENDER_SCALE)))
            wide_surface.blit(pipe_lower_hr, (int(lPipe['x'] * RENDER_SCALE), int(lPipe['y'] * RENDER_SCALE)))

        # Draw base (tiled, high-res) - scroll speed also scaled
        basex = -((-basex + 4 * SPEED_FACTOR) % base_width)
        base_width_hr = base_img_hr.get_width()
        for x in range(int(basex * RENDER_SCALE), WIDE_WIDTH, base_width_hr):
            wide_surface.blit(base_img_hr, (x, BASEY_HR))

        # Draw bird (scale coordinates to high-res)
        wide_surface.blit(player_img_hr, (int(bird.x * RENDER_SCALE), int(bird.y * RENDER_SCALE)))

        # Blit at render resolution; SDL scales to the display on the GPU
        screen.blit(wide_surface, (0, 0))
        pygame.display.flip()
        clock.tick_busy_loop(60)  # More precise timing than tick()


def run_model_game(screen, game_surface, font, model_name):
    """Run a trained model - watch single AI bird play."""
    load_random_sprites()

    # Load or create bird
    if model_name:
        bird = load_model(model_name)
    else:
        bird = BirdNet()

    bird.x = SCREENWIDTH * 0.2
    bird.y = SCREENHEIGHT / 2
    bird.birdVelY = 0

    basex = 0
    baseShift = IMAGES['base'].get_width() - SCREENWIDTH

    newPipe1 = getRandomPipe()
    newPipe2 = getRandomPipe()
    upperPipes = [
        {'x': SCREENWIDTH + 200, 'y': newPipe1[0]['y']},
        {'x': SCREENWIDTH + 200 + PIPE_SPACING, 'y': newPipe2[0]['y']},
    ]
    lowerPipes = [
        {'x': SCREENWIDTH + 200, 'y': newPipe1[1]['y']},
        {'x': SCREENWIDTH + 200 + PIPE_SPACING, 'y': newPipe2[1]['y']},
    ]

    score = 0
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            if event.type == KEYDOWN and event.key == K_ESCAPE:
                return STATE_MENU

        # AI decision - both pipes visible (5 inputs)
        pipe1_x = upperPipes[0]['x']
        pipe1_gap_y = lowerPipes[0]['y']
        dx1 = (pipe1_x + 20) - (bird.x + 12)
        dy1 = (bird.y + 12) - (pipe1_gap_y - 50)

        if len(upperPipes) > 1:
            pipe2_x = upperPipes[1]['x']
            pipe2_gap_y = lowerPipes[1]['y']
        else:
            pipe2_x = pipe1_x + PIPE_SPACING
            pipe2_gap_y = pipe1_gap_y

        dx2 = (pipe2_x + 20) - (bird.x + 12)
        dy2 = (bird.y + 12) - (pipe2_gap_y - 50)

        bird.set_input(dx1, dy1, dx2, dy2, bird.birdVelY)
        if bird.fly_up() and bird.y > 0:
            bird.birdVelY = FLAP_STRENGTH

        # Physics
        if bird.birdVelY < MAX_FALL_SPEED:
            bird.birdVelY += GRAVITY
        bird.y += bird.birdVelY

        # Move pipes
        for uPipe, lPipe in zip(upperPipes, lowerPipes):
            uPipe['x'] += PIPE_SPEED
            lPipe['x'] += PIPE_SPEED

        if upperPipes[-1]['x'] < SCREENWIDTH - PIPE_SPACING:
            newPipe = getRandomPipe()
            upperPipes.append(newPipe[0])
            lowerPipes.append(newPipe[1])

        if upperPipes[0]['x'] < -PIPE_WIDTH:
            upperPipes.pop(0)
            lowerPipes.pop(0)

        # Score
        playerMidPos = bird.x + PLAYER_WIDTH / 2
        for pipe in upperPipes:
            pipeMidPos = pipe['x'] + PIPE_WIDTH / 2
            if pipeMidPos <= playerMidPos < pipeMidPos + 4:
                score += 1

        # Crash
        crash = checkCrash({'x': bird.x, 'y': bird.y, 'index': 0}, upperPipes, lowerPipes)
        if crash[0]:
            return STATE_MENU

        # Draw
        basex = -((-basex + 4) % baseShift)
        game_surface.blit(IMAGES['background'], (0, 0))

        for uPipe, lPipe in zip(upperPipes, lowerPipes):
            game_surface.blit(IMAGES['pipe'][0], (uPipe['x'], uPipe['y']))
            game_surface.blit(IMAGES['pipe'][1], (lPipe['x'], lPipe['y']))

        game_surface.blit(IMAGES['base'], (basex, BASEY))
        game_surface.blit(IMAGES['player'][1], (bird.x, bird.y))
        showScore(game_surface, score)

        name_display = model_name if model_name else 'Random'
        draw_text(game_surface, f'Model: {name_display}', 5, 5, font, (255, 255, 255))
        draw_text(game_surface, 'ESC: Menu', 5, 25, font, (255, 255, 255))

        screen.blit(scale_to_screen(game_surface, screen), (0, 0))
        pygame.display.update()
        clock.tick(60)


def train_game(screen, game_surface, font, font_large, model_name, settings=None):
    """Training mode with evolution and multi-run evaluation."""
    import csv
    from datetime import datetime

    load_random_sprites()

    # Use provided settings or defaults
    if settings is None:
        settings = DEFAULT_SETTINGS.copy()

    runs_per_bird = settings.get('runs_per_bird', 3)
    render_skip = settings.get('render_skip', 5)
    headless = settings.get('headless', False)

    # Initialize population with settings
    population = Population(
        bird_num=int(settings['population']),
        parent_fraction=settings['parent_fraction'],
        mutation_rate=settings['mutation_rate'],
        hidden_structure=settings['hidden_structure']
    )

    if model_name:
        # Load weights into all birds
        template = load_model(model_name)
        for idx, bird in enumerate(population.individuals):
            for i, tensor in enumerate(template.tensors):
                bird.tensors[i] = tensor.copy()
            if idx > 0:  # Keep first bird as exact copy, mutate the rest
                bird.mutate(population.mutation_rate)
        # Initialize best_ever with loaded model as baseline
        population.best_ever_weights = [t.copy() for t in template.tensors]

    # Stack tensors for batch inference (must be called after any weight modifications)
    population.stack_tensors(repeats=runs_per_bird)

    birds = population.individuals
    generation = 1

    # Tracking best-ever values
    best_pipes_ever = 0          # Highest pipe count ever achieved
    best_fitness_ever = 0        # Highest fitness value ever (harm/min/avg/geo)
    best_fitness_pipes = 0       # Pipe count when best fitness was achieved
    best_raw_ever = 0            # Highest raw distance in any single run ever

    # Training log for graphs
    training_log = []

    # Diagnostic log for failure analysis
    now = datetime.now()
    diag_outputs_dir = os.path.join(os.path.dirname(__file__), 'outputs', now.strftime('%Y-%m-%d'))
    os.makedirs(diag_outputs_dir, exist_ok=True)
    diag_log_path = os.path.join(diag_outputs_dir, f'{now.strftime("%H%M%S")}_diagnostic.log')
    diag_log = open(diag_log_path, 'w')
    diag_log.write(f"Diagnostic log started at {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
    diag_log.write(f"Settings: pop={settings['population']}, mut={settings['mutation_rate']}, "
                   f"parent={settings['parent_fraction']}, net=5-{'-'.join(str(s) for s in settings['hidden_structure'])}-1, "
                   f"runs={runs_per_bird}, fitness={settings.get('fitness_method', 'min')}\n\n")
    diag_log.flush()

    # Set up live graph (rendered to pygame surface using Agg backend)
    live_graph_surface = None
    last_graph_time = 0.0
    GRAPH_WIDTH = 700
    GRAPH_HEIGHT = 600  # Taller for better visibility

    # Expand window to fit game + graph side by side
    training_window_width = SCREENWIDTH + GRAPH_WIDTH
    training_window_height = max(SCREENHEIGHT, GRAPH_HEIGHT)
    screen = pygame.display.set_mode((training_window_width, training_window_height), pygame.RESIZABLE)
    pygame.display.set_caption('FBML Training')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.backends.backend_agg as agg
        live_plt = plt
    except ImportError:
        live_plt = None
        print("matplotlib not available for live graph")

    def plot_training_graphs(axes, plt_module, title_size=10, label_size=9, tick_size=8):
        """
        Populate 2x2 axes with training graphs. SSOT for live and saved graphs.
        Returns add_pipes_axis helper for caller to use after plotting.
        """
        fitness_method = settings.get('fitness_method', 'min')
        fitness_label = FITNESS_LABELS.get(fitness_method, fitness_method)

        # Extract data from training_log
        gens = [r['generation'] for r in training_log]
        gen_best_fitness = [r['gen_best_fitness'] for r in training_log]
        mean_fitness = [r['mean_fitness'] for r in training_log]
        sigmas = [r['sigma'] for r in training_log]
        gen_best_pipes = [r['gen_best_pipes'] for r in training_log]
        gen_best_raw = [r['gen_best_raw'] for r in training_log]
        winner_min = [r['winner_min'] for r in training_log]
        winner_max = [r['winner_max'] for r in training_log]

        def add_pipes_axis(ax, color='gray', fontsize=None):
            ax2 = ax.twinx()
            ymin, ymax = ax.get_ylim()
            ax2.set_ylim(ymin / PIPE_SPACING, ymax / PIPE_SPACING)
            ax2.set_ylabel('≈ Pipes', fontsize=fontsize or label_size - 2, color=color)
            ax2.tick_params(labelsize=tick_size - 2, colors=color)
            return ax2

        # Best Fitness with min/max run range
        latest_min = winner_min[-1] / PIPE_SPACING if winner_min else 0
        latest_max = winner_max[-1] / PIPE_SPACING if winner_max else 0
        axes[0, 0].fill_between(gens, winner_min, winner_max, alpha=0.2, color='blue',
                                 label=f'min/max: {latest_min:.1f}/{latest_max:.1f}')
        latest_fitness = gen_best_fitness[-1] if gen_best_fitness else 0
        latest_pipes = latest_fitness / PIPE_SPACING
        axes[0, 0].plot(gens, gen_best_fitness, 'b-', linewidth=2, label=f'Fitness: {latest_pipes:.1f} pipes')
        axes[0, 0].set_title(f'Most Fit Bird ({fitness_label}) ± min/max', fontsize=title_size)
        axes[0, 0].set_xlabel('Gen', fontsize=label_size)
        axes[0, 0].set_ylabel('Fitness (dist)', fontsize=label_size, color='blue')
        axes[0, 0].tick_params(labelsize=tick_size, colors='blue')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend(loc='upper left', fontsize=tick_size - 1)
        add_pipes_axis(axes[0, 0])

        # Mean Fitness with std band
        axes[0, 1].plot(gens, mean_fitness, 'g-', linewidth=2, label='Mean')
        axes[0, 1].fill_between(gens,
            [m - s for m, s in zip(mean_fitness, sigmas)],
            [m + s for m, s in zip(mean_fitness, sigmas)],
            alpha=0.3, color='green')
        axes[0, 1].set_title('Mean Fitness ± σ', fontsize=title_size)
        axes[0, 1].set_xlabel('Gen', fontsize=label_size)
        axes[0, 1].set_ylabel('Fitness (dist)', fontsize=label_size, color='green')
        axes[0, 1].tick_params(labelsize=tick_size, colors='green')
        axes[0, 1].grid(True, alpha=0.3)
        add_pipes_axis(axes[0, 1])

        # Best Raw Distance (single run max)
        axes[1, 0].plot(gens, gen_best_raw, 'c-', linewidth=2)
        axes[1, 0].set_title('Best Raw (single run)', fontsize=title_size)
        axes[1, 0].set_xlabel('Gen', fontsize=label_size)
        axes[1, 0].set_ylabel('Distance', fontsize=label_size, color='darkcyan')
        axes[1, 0].tick_params(labelsize=tick_size, colors='darkcyan')
        axes[1, 0].grid(True, alpha=0.3)
        add_pipes_axis(axes[1, 0])

        # Best Pipes
        axes[1, 1].plot(gens, gen_best_pipes, 'r-', linewidth=2)
        axes[1, 1].set_title('Best Pipes', fontsize=title_size)
        axes[1, 1].set_xlabel('Gen', fontsize=label_size)
        axes[1, 1].set_ylabel('Pipes', fontsize=label_size, color='red')
        axes[1, 1].tick_params(labelsize=tick_size, colors='red')
        axes[1, 1].grid(True, alpha=0.3)

        return fitness_label

    def update_live_graph():
        """Update the live training graph, render to pygame surface."""
        nonlocal live_graph_surface, last_graph_time
        # Nothing shows it in headless mode, and a redraw costs ~0.6 s, so
        # skip it there and rate-limit it otherwise.
        if headless or not live_plt or not training_log:
            return
        now = time.time()
        if now - last_graph_time < LIVE_GRAPH_INTERVAL:
            return
        last_graph_time = now

        try:
            # Create figure sized for the graph panel
            dpi = 100
            fig, axes = live_plt.subplots(2, 2, figsize=(GRAPH_WIDTH/dpi, GRAPH_HEIGHT/dpi), dpi=dpi)

            # Use shared plotting function (SSOT)
            fitness_label = plot_training_graphs(axes, live_plt, title_size=10, label_size=9, tick_size=8)

            # Settings subtitle
            struct_str = '-'.join(str(s) for s in settings['hidden_structure'])
            settings_text = (f"Pop:{settings['population']} Mut:{settings['mutation_rate']} "
                            f"Par:{settings['parent_fraction']*100:.0f}% Net:5-{struct_str}-1 "
                            f"Runs:{runs_per_bird} Fit:{fitness_label}")
            fig.suptitle(settings_text, fontsize=7, color='gray', y=0.99)

            fig.tight_layout(rect=[0, 0, 1, 0.97])

            # Render to pygame surface
            canvas = agg.FigureCanvasAgg(fig)
            canvas.draw()
            raw_data = canvas.buffer_rgba()
            size = canvas.get_width_height()

            # Free old surface before creating new one
            if live_graph_surface is not None:
                del live_graph_surface

            live_graph_surface = pygame.image.frombuffer(raw_data, size, "RGBA")

            # Explicitly cleanup matplotlib objects to prevent memory leaks
            live_plt.close(fig)
            del canvas
            del raw_data
        except Exception as e:
            print(f"Error updating live graph: {e}")

    clock = pygame.time.Clock()

    def save_and_generate_graphs():
        """Save model and generate training graphs."""
        import io

        # Prepare best bird for saving
        if population.best_ever_weights is not None:
            best_bird = BirdNet(hidden_structure=settings['hidden_structure'])
            for i, tensor in enumerate(population.best_ever_weights):
                best_bird.tensors[i] = tensor.copy()
        else:
            population.sort()
            best_bird = population.individuals[0]

        # Generate graph first (to show while naming)
        graph_surface = None
        fig = None
        plt = None
        if training_log:
            try:
                import matplotlib
                matplotlib.use('Agg')  # Non-interactive backend
                import matplotlib.pyplot as plt
            except ImportError:
                plt = None

        if plt and training_log:
            fig, axes = plt.subplots(2, 2, figsize=(14, 9))

            # Use shared plotting function (SSOT) - larger fonts for saved graph
            fitness_label = plot_training_graphs(axes, plt, title_size=12, label_size=11, tick_size=10)

            # Settings summary as subtitle
            struct_str = '-'.join(str(s) for s in settings['hidden_structure'])
            settings_text = (f"Pop: {settings['population']} | Mut: {settings['mutation_rate']} | "
                            f"Parents: {settings['parent_fraction']*100:.0f}% | Net: 5-{struct_str}-1 | "
                            f"Runs: {runs_per_bird} | Fitness: {fitness_label}")
            fig.suptitle(settings_text, fontsize=10, color='gray', y=0.98)

            plt.tight_layout(rect=[0, 0, 1, 0.96])

            # Render to pygame surface
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100)
            buf.seek(0)
            graph_surface = pygame.image.load(buf, 'graph.png')
            buf.close()

        # Prompt for model name with graph as background (None = skip saving)
        default_name = f"gen{generation}_best{int(population.best_ever_distance)}"
        save_name = name_model_screen(screen, game_surface, font, font_large, default_name, graph_surface)

        if save_name:
            save_model(best_bird, save_name, settings)

            # Create outputs directory structure: outputs/YYYY-MM-DD/
            now = datetime.now()
            outputs_dir = os.path.join(os.path.dirname(__file__), 'outputs', now.strftime('%Y-%m-%d'))
            os.makedirs(outputs_dir, exist_ok=True)
            log_file = os.path.join(outputs_dir, f'{now.strftime("%H%M%S")}_{save_name}.csv')

            # Save CSV log
            if training_log:
                with open(log_file, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=['generation', 'gen_best_fitness', 'mean_fitness', 'sigma', 'gen_best_pipes', 'gen_best_raw', 'winner_min', 'winner_max'])
                    writer.writeheader()
                    writer.writerows(training_log)
                print(f"Training log saved to {log_file}")

                # Save graph file
                if fig and plt:
                    graph_file = log_file.replace('.csv', '.png')
                    fig.savefig(graph_file, dpi=150)
                    plt.close(fig)
                    print(f"Training graphs saved to {graph_file}")
        else:
            print("Skipped saving model")
            if fig and plt:
                plt.close(fig)

        # Close diagnostic log
        diag_log.close()
        print(f"Diagnostic log saved to {diag_log_path}")

    fitness_method = settings.get('fitness_method', 'min')
    fitness_label = FITNESS_LABELS.get(fitness_method, fitness_method)
    # Under min fitness a bird's score is settled by its first death, so its
    # other runs need not be flown out.
    stop_at_first_death = fitness_method == 'min'

    num_birds = len(birds)
    bird_x = SCREENWIDTH * 0.2

    # Cache image references to avoid dict lookups in render loop
    bg_img = IMAGES['background']
    pipe_upper_img = IMAGES['pipe'][0]
    pipe_lower_img = IMAGES['pipe'][1]
    base_img = IMAGES['base']
    player_img = IMAGES['player'][1]

    # Split the birds across processes. Slices are whole birds, so every run
    # of a bird lands in the same slice. The main process flies slice 0 and
    # renders it; the pool flies the rest.
    processes = min(SIM_PROCESSES, num_birds)
    bounds = np.linspace(0, num_birds, processes + 1, dtype=int)
    slices = list(zip(bounds[:-1], bounds[1:]))
    pool = None
    if processes > 1:
        os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
        pool = multiprocessing.get_context('spawn').Pool(
            processes - 1, initializer=_init_sim_worker,
            initargs=(PLAYER_WIDTH, PLAYER_HEIGHT, PIPE_WIDTH, PIPE_HEIGHT))
    main_slice_instances = int(slices[0][1] - slices[0][0]) * runs_per_bird
    slice_label = f' (slice 1/{processes})' if processes > 1 else ''

    basex = 0
    baseShift = IMAGES['base'].get_width() - SCREENWIDTH
    render_counter = 0
    headless_update_counter = 0
    headless_last_time = 0.0

    def on_frame(pipes, bird_y, alive, run_of_slot, score, num_alive):
        """Events, rendering and headless status for the main slice, once a
        frame. Returns True when the user asked to save and exit."""
        nonlocal basex, render_counter, headless_update_counter, headless_last_time
        render_counter -= 1
        headless_update_counter += 1

        # In headless mode, use pump() and only check events every 1000 frames
        if headless:
            if headless_update_counter % 1000 == 0:
                pygame.event.pump()  # Prevents OS from thinking app is frozen
                for event in pygame.event.get():
                    if event.type == QUIT:
                        pygame.quit()
                        sys.exit()
                    if event.type == KEYDOWN and event.key == K_ESCAPE:
                        return True
        else:
            for event in pygame.event.get():
                if event.type == QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == KEYDOWN and event.key == K_ESCAPE:
                    return True

        # Render every N frames (physics runs every frame regardless)
        if not headless and render_counter <= 0:
            render_counter = render_skip  # Reset counter
            basex = -((-basex + 20) % baseShift)
            game_surface.blit(bg_img, (0, 0))

            # One run is drawn; the rest are simulated alongside it.
            for pipe in pipes:
                gap_y = float(pipe['gap_run'][0])
                game_surface.blit(pipe_upper_img, (pipe['x'], gap_y - PIPEGAPSIZE - PIPE_HEIGHT))
                game_surface.blit(pipe_lower_img, (pipe['x'], gap_y))

            game_surface.blit(base_img, (basex, BASEY))

            # Draw the alive birds belonging to the displayed run.
            # tolist() hands pygame plain floats; it rejects numpy scalars
            for y in bird_y[(run_of_slot == 0) & alive].tolist():
                game_surface.blit(player_img, (bird_x, y))

            showScore(game_surface, score)

            # Stats
            draw_text(game_surface, f'Gen: {generation}  Runs: {runs_per_bird} in parallel', 5, 5, font, (255, 255, 255))
            draw_text(game_surface, f'Alive: {num_alive}/{main_slice_instances}{slice_label}', 5, 25, font, (255, 255, 255))
            draw_text(game_surface, f'Best Pipes: {best_pipes_ever} | Raw: {best_raw_ever:.0f}', 5, 50, font, (255, 255, 255))
            draw_text(game_surface, f'Best {fitness_label}: {best_fitness_ever:.0f}', 5, 70, font, (255, 200, 100))
            draw_text(game_surface, 'ESC: Save & Exit', 5, SCREENHEIGHT - 20, font, (255, 255, 0))

            # Blit game to left side, graph to right side
            screen.fill((30, 30, 30))  # Dark background for graph area
            screen.blit(game_surface, (0, 0))
            if live_graph_surface:
                screen.blit(live_graph_surface, (SCREENWIDTH, 0))
            pygame.display.update()
            clock.tick(60)

        # Headless mode: periodic status updates every ~5000 frames
        if headless and headless_update_counter >= 5000:
            now = time.time()
            fps = 5000 / (now - headless_last_time) if (now - headless_last_time) > 0 else 0
            headless_last_time = now
            headless_update_counter = 0
            print(f"\rGen {generation} | Pipes: {score} | Alive: {num_alive}/{main_slice_instances}{slice_label} | {fps:.0f} FPS", end="")
            pygame.display.flip()  # Minimal update to keep pygame happy
        return False

    while True:  # Generation loop
        render_counter = 0
        headless_update_counter = 0
        headless_last_time = time.time()

        # Every slice draws its pipes from the same seed, so all processes
        # fly the same course this generation.
        net = population.batch_net
        gap_seed = random.getrandbits(63)
        jobs = [pool.apply_async(_simulate_slice,
                                 (slice_layers(net, start * runs_per_bird, stop * runs_per_bird),
                                  stop - start, runs_per_bird, gap_seed, stop_at_first_death))
                for start, stop in slices[1:]]
        start, stop = slices[0]
        main_net = net if processes == 1 else BatchNet(slice_layers(net, 0, stop * runs_per_bird))
        main_result = simulate_generation(main_net, stop - start, runs_per_bird, gap_seed,
                                          stop_at_first_death, on_frame)
        if main_result is None:
            if pool is not None:
                pool.terminate()
            save_and_generate_graphs()
            return STATE_MENU
        results = [main_result] + [job.get() for job in jobs]

        # Slices are contiguous bird ranges, so concatenating keeps
        # instance = bird_idx * runs_per_bird + run_idx across the population.
        merged = {key: np.concatenate([r[key] for r in results])
                  for key in ('distances', 'scores', 'death_y', 'death_vel', 'death_kind', 'death_pipes')}
        merged['gap_log'] = max((r['gap_log'] for r in results), key=len)
        gen_best_pipes = max(r['score'] for r in results)  # Best pipe count this generation
        gen_best_raw = float(np.max(merged['distances']))   # Best raw distance (single run) this generation

        # The flat per-instance arrays reshape straight into (bird, run).
        distances_array = merged['distances'].reshape(num_birds, runs_per_bird)
        cumulative_scores = merged['scores'].reshape(num_birds, runs_per_bird).sum(axis=1)

        # After all runs: calculate fitness based on method (vectorized for Mac Silicon)

        if fitness_method == 'avg':
            fitness_values = np.mean(distances_array, axis=1)
        elif fitness_method == 'min':
            fitness_values = np.min(distances_array, axis=1)
        elif fitness_method == 'geo':
            # Geometric mean: (d1 * d2 * ... * dn)^(1/n)
            safe_distances = np.maximum(distances_array, 1)  # Avoid zero
            fitness_values = np.prod(safe_distances, axis=1) ** (1.0 / runs_per_bird)
        elif fitness_method == 'harm':
            # Harmonic mean: n / (1/d1 + 1/d2 + ... + 1/dn)
            safe_distances = np.maximum(distances_array, 1)  # Avoid zero
            fitness_values = runs_per_bird / np.sum(1.0 / safe_distances, axis=1)
        else:
            fitness_values = np.mean(distances_array, axis=1)  # Fallback to avg

        for i, bird in enumerate(birds):
            bird.distance = fitness_values[i]

        # Sort using numpy argsort (faster than Python sorted with lambda)
        sorted_indices = np.argsort(-fitness_values)  # Negative for descending
        birds[:] = [birds[i] for i in sorted_indices]
        distances_array = distances_array[sorted_indices]
        cumulative_scores = cumulative_scores[sorted_indices]

        # Calculate stats for logging (birds now sorted by fitness, best is index 0)
        fitness_values = fitness_values[sorted_indices]
        mean_fitness = sum(fitness_values) / len(fitness_values)
        sigma = (sum((d - mean_fitness) ** 2 for d in fitness_values) / len(fitness_values)) ** 0.5
        gen_best_fitness = birds[0].distance

        # Min/max individual runs for the winning bird (for graph range display)
        winner_min_run = float(np.min(distances_array[0]))
        winner_max_run = float(np.max(distances_array[0]))

        # Failure analysis of the best bird's actual training runs
        write_best_bird_diagnostic(best_bird_runs(merged, int(sorted_indices[0]), runs_per_bird),
                                   generation, diag_log, gen_best_fitness, fitness_label,
                                   winner_min_run, winner_max_run)

        # Pipes for the best fitness bird this generation
        best_fitness_bird_pipes = cumulative_scores[0] // runs_per_bird

        # Update best-ever tracking
        if gen_best_pipes > best_pipes_ever:
            best_pipes_ever = gen_best_pipes

        if gen_best_raw > best_raw_ever:
            best_raw_ever = gen_best_raw

        if gen_best_fitness > best_fitness_ever:
            best_fitness_ever = gen_best_fitness
            best_fitness_pipes = best_fitness_bird_pipes

        # Log this generation
        training_log.append({
            'generation': generation,
            'gen_best_fitness': gen_best_fitness,
            'mean_fitness': mean_fitness,
            'sigma': sigma,
            'gen_best_pipes': gen_best_pipes,
            'gen_best_raw': gen_best_raw,
            'winner_min': winner_min_run,
            'winner_max': winner_max_run,
        })

        # Update live graph
        update_live_graph()

        # Clear line if headless (run progress uses \r), then print gen summary
        if headless:
            print("\r" + " " * 80 + "\r", end="")  # Clear the run progress line
        print(f"Gen {generation} | Pipes: {gen_best_pipes} (best: {best_pipes_ever}) | Raw: {gen_best_raw:.0f} (best: {best_raw_ever:.0f}) | {fitness_label}: {gen_best_fitness:.0f} (best: {best_fitness_ever:.0f}) | Mean: {mean_fitness:.0f} | σ: {sigma:.0f}")

        # Evolve population and re-stack tensors for batch inference
        population.evolve()

        population.stack_tensors(repeats=runs_per_bird)
        generation += 1

        # Output best bird weights every 10 generations
        if generation % 10 == 1:  # After gen 10, 20, 30, etc. (generation already incremented)
            best_bird = population.individuals[0]
            print(f"\n=== Best Bird Weights (Gen {generation - 1}) ===")
            for i, tensor in enumerate(best_bird.tensors):
                print(f"Layer {i} ({tensor.shape[0]}x{tensor.shape[1]}):")
                print(tensor)
            print("=" * 40 + "\n")


def draw_gaps(gap_rng, num_runs, dtype):
    """One pipe's spawn x, plus its lower-pipe y in each run.

    Pipes advance identically in every run, so only the gap varies between
    them. Drawing from a seeded generator lets every process simulating a
    slice of the population meet the same pipes.
    """
    gaps = gap_rng.integers(GAP_Y_MIN, GAP_Y_MAX, num_runs) + PIPEGAPSIZE
    return PIPE_SPAWN_X, gaps.astype(dtype)


def make_pipe(x, gap_run, run_of_slot):
    """Per-instance collision bands for one pipe.

    `gap_run` holds the pipe's lower-pipe y per run; every bird in a run meets
    the same pipe, so the instance-level view is a gather. The bands are the
    AABB test rearranged to compare against bird_y directly, which leaves the
    per-frame test at four comparisons and no temporaries.
    """
    gap = gap_run[run_of_slot]
    upper_y = gap - PIPEGAPSIZE - PIPE_HEIGHT
    return {
        'x': x,
        'gap_run': gap_run,
        'gap': gap,
        'up_lo': upper_y - PLAYER_HEIGHT + COLLISION_MARGIN,
        'up_hi': upper_y + PIPE_HEIGHT - COLLISION_MARGIN,
        'lo_lo': gap - PLAYER_HEIGHT + COLLISION_MARGIN,
        'lo_hi': gap + PIPE_HEIGHT - COLLISION_MARGIN,
    }


def getRandomPipe():
    """Returns a randomly generated pipe."""
    gapY = random.randrange(GAP_Y_MIN, GAP_Y_MAX)
    return [
        {'x': PIPE_SPAWN_X, 'y': gapY - PIPE_HEIGHT},
        {'x': PIPE_SPAWN_X, 'y': gapY + PIPEGAPSIZE},
    ]


def classify_deaths(yd, slots, pipes, ground_limit, player_left, player_right):
    """Crash kind for the slots that died this frame, from their final y."""
    kind = np.full(yd.shape[0], CRASH_STOPPED, dtype=np.int8)
    for pipe in pipes:
        pipe_x = pipe['x']
        if player_right >= pipe_x and player_left <= pipe_x + PIPE_WIDTH:
            kind[(yd >= np.take(pipe['up_lo'], slots)) & (yd <= np.take(pipe['up_hi'], slots))] = CRASH_UPPER
            kind[(yd >= np.take(pipe['lo_lo'], slots)) & (yd <= np.take(pipe['lo_hi'], slots))] = CRASH_LOWER
    kind[yd >= ground_limit] = CRASH_FLOOR
    kind[yd < 0] = CRASH_CEILING
    return kind


def simulate_generation(net, num_birds, runs_per_bird, gap_seed, stop_at_first_death, on_frame=None):
    """Fly every instance in `net` until all are dead; return per-instance results.

    Instance index is bird_idx * runs_per_bird + run_idx. Runs differ only in
    their gap heights - the pipes advance identically in all of them - so one
    instance array covers the lot and NumPy's per-call overhead is paid once
    per frame rather than once per frame per run.

    With `stop_at_first_death` a bird's remaining runs end the moment its
    first run dies. That is exact for min fitness: every other run of the
    bird is still alive, hence longer, so the minimum is already known.

    `on_frame`, if given, is called every frame with the live state and may
    return True to abort, in which case None is returned.
    """
    gravity = GRAVITY
    max_fall = MAX_FALL_SPEED
    flap_strength = FLAP_STRENGTH
    pipe_speed = PIPE_SPEED
    pipe_dist = abs(PIPE_SPEED)
    pipe_mid_offset = PIPE_WIDTH / 2
    # bird_y + PLAYER_HEIGHT >= BASEY - 1, rearranged onto bird_y
    ground_limit = BASEY - 1 - PLAYER_HEIGHT

    # Birds never move horizontally, so every horizontal test (pipe overlap,
    # scoring) is the same question for all of them - keep it scalar.
    margin = COLLISION_MARGIN
    bird_x = SCREENWIDTH * 0.2
    player_left = bird_x + margin
    player_right = bird_x + PLAYER_WIDTH - margin
    player_mid = bird_x + PLAYER_WIDTH / 2

    dtype = net.dtype
    num_instances = net.n
    active_net = net
    gap_rng = np.random.default_rng(gap_seed)

    live_ids = np.arange(num_instances)      # compact slot -> instance index
    run_of_slot = live_ids % runs_per_bird   # compact slot -> run index
    bird_of_slot = live_ids // runs_per_bird
    bird_y = np.full(num_instances, SCREENHEIGHT / 2.0, dtype=dtype)
    bird_vel = np.zeros(num_instances, dtype=dtype)
    alive = np.ones(num_instances, dtype=bool)
    num_alive = num_instances
    bird_done = np.zeros(num_birds, dtype=bool)

    # Frame scratch, reallocated only when the field compacts. Reusing it
    # keeps the hot loop free of per-frame temporaries.
    dy1 = np.empty(num_instances, dtype=dtype)
    dy2 = np.empty(num_instances, dtype=dtype)
    dead = np.empty(num_instances, dtype=bool)
    scratch = np.empty(num_instances, dtype=bool)
    scratch2 = np.empty(num_instances, dtype=bool)

    pipes = []
    gap_log = []  # lower-pipe y per run, in spawn order
    for offset in (0, PIPE_SPACING):
        _, gaps = draw_gaps(gap_rng, runs_per_bird, dtype)
        gap_log.append(gaps)
        pipes.append(make_pipe(SCREENWIDTH + 200 + offset, gaps, run_of_slot))

    score = 0
    frame_count = 0
    # Indexed by instance, written once when that instance dies: every
    # living bird gains the same distance each frame, so its total is fixed
    # by the frame it died on.
    run_distances = np.zeros(num_instances)
    run_scores = np.zeros(num_instances, dtype=np.int32)
    death_y = np.zeros(num_instances, dtype=np.float32)
    death_vel = np.zeros(num_instances, dtype=np.float32)
    death_kind = np.zeros(num_instances, dtype=np.int8)
    death_pipes = np.zeros(num_instances, dtype=np.int32)  # pipes spawned by then

    while True:
        if on_frame is not None and on_frame(pipes, bird_y, alive, run_of_slot, score, num_alive):
            return None

        frame_count += 1

        # Batched AI decisions - both pipes visible (5 inputs).
        # Horizontal distance is identical for every bird, so it stays a
        # scalar; the vertical ones land straight in reused buffers.
        pipe1 = pipes[0]
        dx1 = (pipe1['x'] + 20) - (bird_x + 12)
        np.subtract(bird_y, pipe1['gap'], out=dy1)

        # Second pipe (if exists, else extrapolate from first)
        if len(pipes) > 1:
            pipe2 = pipes[1]
            dx2 = (pipe2['x'] + 20) - (bird_x + 12)
            np.subtract(bird_y, pipe2['gap'], out=dy2)
        else:
            dx2 = dx1 + PIPE_SPACING
            np.subtract(bird_y, pipe1['gap'], out=dy2)

        # (bird_y + 12) - (gap_y - 50)
        dy1 += 62.0
        dy2 += 62.0

        should_flap = active_net.forward(dx1, dy1, dx2, dy2, bird_vel)
        # Apply flaps (only for birds above y=0)
        np.greater(bird_y, 0, out=scratch)
        should_flap &= scratch
        np.copyto(bird_vel, flap_strength, where=should_flap)

        # Vectorized physics update. Dead slots are carried along until the
        # next compaction; nothing reads them.
        bird_vel += gravity
        np.minimum(bird_vel, max_fall, out=bird_vel)
        bird_y += bird_vel

        # Move pipes
        for pipe in pipes:
            pipe['x'] += pipe_speed

        if pipes[-1]['x'] < SCREENWIDTH - PIPE_SPACING:
            spawn_x, gaps = draw_gaps(gap_rng, runs_per_bird, dtype)
            gap_log.append(gaps)
            pipes.append(make_pipe(spawn_x, gaps, run_of_slot))

        if pipes[0]['x'] < -PIPE_WIDTH:
            pipes.pop(0)

        # Scoring: all birds share an x, so clearing a pipe is one global
        # event rather than a per-bird test.
        for pipe in pipes:
            pipe_mid = pipe['x'] + pipe_mid_offset
            if pipe_mid <= player_mid < pipe_mid + 4:
                score += 1
                break

        # Ground/ceiling collision (single numpy operation for all birds)
        np.greater_equal(bird_y, ground_limit, out=dead)
        np.less(bird_y, 0, out=scratch)
        dead |= scratch

        # Pipe collision. The horizontal half of the AABB test is the same
        # for every bird, so it is one scalar check per pipe; the vertical
        # half was rearranged into bands on bird_y when the pipe spawned,
        # leaving four comparisons and no temporaries.
        for pipe in pipes:
            pipe_x = pipe['x']
            if player_right >= pipe_x and player_left <= pipe_x + PIPE_WIDTH:
                np.greater_equal(bird_y, pipe['up_lo'], out=scratch)
                np.less_equal(bird_y, pipe['up_hi'], out=scratch2)
                scratch &= scratch2
                dead |= scratch
                np.greater_equal(bird_y, pipe['lo_lo'], out=scratch)
                np.less_equal(bird_y, pipe['lo_hi'], out=scratch2)
                scratch &= scratch2
                dead |= scratch

        np.logical_and(dead, alive, out=scratch)
        if scratch.any():
            if stop_at_first_death:
                # Every other run of a bird that just died is longer than the
                # one that killed it, so its minimum is settled: end them too.
                bird_done[bird_of_slot[scratch]] = True
                np.take(bird_done, bird_of_slot, out=scratch2)
                scratch2 &= alive
                scratch |= scratch2
            dead_slots = np.flatnonzero(scratch)
            dead_ids = live_ids[dead_slots]
            np.logical_not(scratch, out=scratch2)
            alive &= scratch2
            run_distances[dead_ids] = frame_count * pipe_dist
            run_scores[dead_ids] = score
            death_pipes[dead_ids] = len(gap_log)
            yd = bird_y[dead_slots]
            death_y[dead_ids] = yd
            death_vel[dead_ids] = bird_vel[dead_slots]
            death_kind[dead_ids] = classify_deaths(yd, dead_slots, pipes, ground_limit, player_left, player_right)
            num_alive -= dead_slots.shape[0]

            if num_alive == 0:
                break

            # Compact once the field has halved, so the per-frame cost
            # tracks the survivors rather than the starting population.
            num_slots = alive.shape[0]
            if num_alive * 2 <= num_slots and num_slots > 16:
                keep = np.flatnonzero(alive)
                live_ids = live_ids[keep]
                run_of_slot = run_of_slot[keep]
                bird_of_slot = bird_of_slot[keep]
                bird_y = bird_y[keep]
                bird_vel = bird_vel[keep]
                alive = np.ones(num_alive, dtype=bool)
                active_net = net.subset(live_ids)
                dy1 = np.empty(num_alive, dtype=dtype)
                dy2 = np.empty(num_alive, dtype=dtype)
                dead = np.empty(num_alive, dtype=bool)
                scratch = np.empty(num_alive, dtype=bool)
                scratch2 = np.empty(num_alive, dtype=bool)
                pipes = [make_pipe(p['x'], p['gap_run'], run_of_slot) for p in pipes]

    return {
        'distances': run_distances,
        'scores': run_scores,
        'score': score,
        'death_y': death_y,
        'death_vel': death_vel,
        'death_kind': death_kind,
        'death_pipes': death_pipes,
        'gap_log': np.stack(gap_log),
    }


def _init_sim_worker(player_w, player_h, pipe_w, pipe_h):
    """Pool initializer: workers never load sprites, so hand them the geometry."""
    global PLAYER_WIDTH, PLAYER_HEIGHT, PIPE_WIDTH, PIPE_HEIGHT
    PLAYER_WIDTH, PLAYER_HEIGHT, PIPE_WIDTH, PIPE_HEIGHT = player_w, player_h, pipe_w, pipe_h


def _simulate_slice(layers, num_birds, runs_per_bird, gap_seed, stop_at_first_death):
    """Pool task: simulate one slice of the population."""
    return simulate_generation(BatchNet(layers), num_birds, runs_per_bird, gap_seed, stop_at_first_death)


def slice_layers(net, start, stop):
    """Contiguous copies of instances [start, stop) of every layer."""
    return [np.ascontiguousarray(W[:, :, start:stop]) for W in net.layers]


def showScore(surface, score):
    """Display score on surface."""
    scoreDigits = [int(x) for x in list(str(score))]
    totalWidth = sum(IMAGES['numbers'][d].get_width() for d in scoreDigits)
    Xoffset = (SCREENWIDTH - totalWidth) / 2
    for digit in scoreDigits:
        surface.blit(IMAGES['numbers'][digit], (Xoffset, SCREENHEIGHT * 0.1))
        Xoffset += IMAGES['numbers'][digit].get_width()


def checkCrash(player, upperPipes, lowerPipes):
    """Returns True if player collides with base or pipes."""
    # Ground/ceiling collision
    if player['y'] + PLAYER_HEIGHT >= BASEY - 1 or player['y'] < 0:
        return [True, True]

    # Use pre-allocated Rect objects (updated in place)
    margin = COLLISION_MARGIN
    _player_rect.x = player['x'] + margin
    _player_rect.y = player['y'] + margin

    for i, (uPipe, lPipe) in enumerate(zip(upperPipes, lowerPipes)):
        if i >= len(_pipe_rects):
            break
        uRect, lRect = _pipe_rects[i]
        uRect.x, uRect.y = uPipe['x'], uPipe['y']
        lRect.x, lRect.y = lPipe['x'], lPipe['y']

        if _player_rect.colliderect(uRect) or _player_rect.colliderect(lRect):
            return [True, False]

    return [False, False]


def classify_gap(gap_y):
    """Classify gap as LOW/MID/HIGH based on Y position."""
    if gap_y > 300:
        return 'LOW'
    elif gap_y < 200:
        return 'HIGH'
    return 'MID'


def calc_difficulty(gap_history):
    """Calculate difficulty score based on gap transitions.
    Higher score = harder (more/larger gap jumps).
    Returns average absolute delta between consecutive gaps."""
    if len(gap_history) < 2:
        return 0.0
    deltas = [abs(gap_history[i+1] - gap_history[i]) for i in range(len(gap_history) - 1)]
    return sum(deltas) / len(deltas)


def best_bird_runs(results, bird_idx, runs_per_bird):
    """Per-run failure records for one bird, from a generation's sim results."""
    gap_log = results['gap_log']
    runs = []
    for run_idx in range(runs_per_bird):
        inst = bird_idx * runs_per_bird + run_idx
        score = int(results['scores'][inst])
        seen = gap_log[:results['death_pipes'][inst], run_idx]
        runs.append({
            'score': score,
            'gap_history': [int(g) for g in gap_log[max(0, score - 5):score, run_idx]],
            'crash_type': CRASH_LABELS[results['death_kind'][inst]],
            'bird_y': float(results['death_y'][inst]),
            'bird_vel': float(results['death_vel'][inst]),
            'difficulty': calc_difficulty(seen.tolist()),
        })
    return runs


def write_best_bird_diagnostic(runs, generation, log_file,
                               fitness_value, fitness_label, train_min, train_max):
    """Log the best bird's worst 3 runs and best run with difficulty."""
    # Sort by score (ascending) to get worst runs first
    results = sorted(runs, key=lambda r: r['score'])

    # Convert training min/max to pipes
    train_min_pipes = train_min / PIPE_SPACING
    train_max_pipes = train_max / PIPE_SPACING
    fitness_pipes = fitness_value / PIPE_SPACING

    log_file.write(f"Gen {generation} | {fitness_label}: {fitness_pipes:.1f} pipes | Train min/max: {train_min_pipes:.1f}/{train_max_pipes:.1f} pipes\n")

    # Log top 3 worst runs
    log_file.write("  WORST RUNS:\n")
    for i, run in enumerate(results[:3]):
        if run['gap_history']:
            gaps_str = ' -> '.join(f"{classify_gap(g)}({g})" for g in run['gap_history'])
        else:
            gaps_str = '(no pipes passed)'

        rank = i + 1
        log_file.write(f"    #{rank}: pipe {run['score']} | diff={run['difficulty']:.1f} | {run['crash_type']} at y={run['bird_y']:.0f}, vel={run['bird_vel']:.1f}\n")
        log_file.write(f"        Gaps: {gaps_str}\n")

    # Log best run
    best = results[-1]
    if best['gap_history']:
        best_gaps_str = ' -> '.join(f"{classify_gap(g)}({g})" for g in best['gap_history'])
    else:
        best_gaps_str = '(no pipes passed)'

    log_file.write("  BEST RUN:\n")
    log_file.write(f"    pipe {best['score']} | diff={best['difficulty']:.1f} | {best['crash_type']} at y={best['bird_y']:.0f}, vel={best['bird_vel']:.1f}\n")
    log_file.write(f"        Gaps: {best_gaps_str}\n")

    log_file.write("\n")
    log_file.flush()


def getHitmask(image):
    """Returns a hitmask using an image's alpha."""
    mask = []
    for x in range(image.get_width()):
        mask.append([])
        for y in range(image.get_height()):
            mask[x].append(bool(image.get_at((x, y))[3]))
    return mask


def main():
    pygame.init()

    # Resizable window, starts at 2x size; SCALED lets SDL upscale on the GPU with vsync
    screen = pygame.display.set_mode((SCREENWIDTH * 2, SCREENHEIGHT * 2), pygame.RESIZABLE | pygame.SCALED, vsync=1)
    # Fixed-size render surface (game logic always uses this resolution)
    game_surface = pygame.Surface((SCREENWIDTH, SCREENHEIGHT))
    pygame.display.set_caption('Flappy Bird ML')

    # Fonts
    font = pygame.font.Font(None, 24)
    font_large = pygame.font.Font(None, 36)

    # Load assets
    load_assets()
    load_random_sprites()

    # Cache image dimensions for performance
    global PLAYER_WIDTH, PLAYER_HEIGHT, PIPE_WIDTH, PIPE_HEIGHT
    global _player_rect, _pipe_rects
    PLAYER_WIDTH = IMAGES['player'][0].get_width()
    PLAYER_HEIGHT = IMAGES['player'][0].get_height()
    PIPE_WIDTH = IMAGES['pipe'][0].get_width()
    PIPE_HEIGHT = IMAGES['pipe'][0].get_height()

    # Pre-allocate Rect objects for collision detection
    margin = COLLISION_MARGIN
    _player_rect = pygame.Rect(0, 0, PLAYER_WIDTH - margin * 2, PLAYER_HEIGHT - margin * 2)
    _pipe_rects = [(pygame.Rect(0, 0, PIPE_WIDTH, PIPE_HEIGHT),
                    pygame.Rect(0, 0, PIPE_WIDTH, PIPE_HEIGHT)) for _ in range(4)]

    # Game state machine
    state = STATE_MENU
    model_name = None
    pending_mode = None
    train_settings = None

    while True:
        if state == STATE_MENU:
            state, pending_mode = main_menu(screen, game_surface, font, font_large)

        elif state == STATE_MODEL_SELECT:
            state, model_name = model_select_menu(screen, game_surface, font, font_large, pending_mode)
            if state == STATE_MENU:
                model_name = None

        elif state == STATE_TRAIN_SETTINGS:
            state, train_settings = train_settings_menu(screen, game_surface, font, font_large, model_name)
            if state == STATE_MENU:
                model_name = None
                train_settings = None

        elif state == STATE_PLAY:
            state = play_game(screen, game_surface, font)
            load_random_sprites()

        elif state == STATE_RUN_MODEL:
            state = run_model_game(screen, game_surface, font, model_name)
            model_name = None
            load_random_sprites()

        elif state == STATE_SCREENSAVER:
            state = screensaver_mode(screen, font)
            load_random_sprites()

        elif state == STATE_TRAIN:
            state = train_game(screen, game_surface, font, font_large, model_name, train_settings)
            model_name = None
            train_settings = None
            load_random_sprites()


if __name__ == '__main__':
    main()
