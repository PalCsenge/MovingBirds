import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

from movingbirds import config
from movingbirds.blender import launcher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIRDS_RANGE = (4, 80)


def build_parser():
    parser = argparse.ArgumentParser(prog="movingbirds", description="Moving Birds – gólyák repülése valódi 2014-es GPS-adatokból "
                                                                     "tanult modellel, Blenderben")
    parser.add_argument("-v", "--verbose", action="store_true", help="részletes naplózás")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train-flock", help="a repülési modell tanítása a 2014-es, másodpercenként követett rajból "
                                                    "(első alkalommal ~233 MB letöltés)")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--dagger-rounds", type=int, default=None,
                       help="javító körök száma: a modell maga repül, és megtanulja, hogyan térjen vissza a valódi útra (alap: 3)")
    train.add_argument("--skip-evaluation", action="store_true", help="a zárt hurkú ellenőrzés kihagyása (gyorsabb)")
    train.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    journey = commands.add_parser("journey", help="vándorlás kattintásra: a terep, az időjárás és a pihenő gólyák előkészítése")
    journey.add_argument("--date", type=date.fromisoformat, help="a nap, ennek az időjárásával repülnek (ÉÉÉÉ-HH-NN, alap: 2014-08-26)")
    journey.add_argument("--time", type=hour_of_day, default=11.0, help="indulás helyi napidőben, ÓÓ:PP (alap: 11:00)")
    journey.add_argument("--birds", type=int, default=30, help="a raj létszáma (4–80, alap: 30)")
    journey.add_argument("--radius", type=float, default=25.0, help="a terep fél szélessége km-ben (5–60, alap: 25)")
    journey.add_argument("--lat", type=float, help="a pihenőhely szélessége (alap: 42.644, a Têt völgye a Canigou lábánál)")
    journey.add_argument("--lon", type=float, help="a pihenőhely hosszúsága (alap: 2.582)")
    journey.add_argument("--terrain-resolution", type=int, default=1024, help="domborzati rács hosszabbik oldala")
    journey.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    worker = commands.add_parser("journey-worker", help="a vándorlás szimulációja Blendernek (JSON-sorok a szabványos be- és kimeneten)")
    worker.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    blender = commands.add_parser("blender", help="a kattintásos vándorlás megnyitása Blenderben")
    blender.add_argument("--camera", choices=("bird", "flock"), default="bird", help="a kamera egy madár vagy az egész raj mögött")
    blender.add_argument("--speed", type=float, help="lejátszási sebesség, 1 = valós idő (alap: 10)")
    blender.add_argument("--blender", help="a Blender futtatható állománya (vagy BLENDER_PATH környezeti változó)")
    blender.add_argument("--background", action="store_true", help="felület nélkül fut, a végén kilép")
    blender.add_argument("--render", type=Path, help="animáció kirenderelése videóba (.mp4)")
    blender.add_argument("--still", type=Path, help="az utolsó képkocka kirenderelése képbe (.png)")
    blender.add_argument("--save", type=Path, help="a jelenet mentése .blend fájlba")
    blender.add_argument("--frames", type=int, help="képkockák száma (alap: a lefutott szimuláció hossza)")
    blender.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"),
                         help="azonnali indulás ide (méter a pihenőhelytől, kelet / észak)")
    blender.add_argument("--journey-seconds", type=int, default=120, help="háttérmódban ennyi mp-et szimulál")
    blender.add_argument("--seed", type=int, default=0)
    blender.add_argument("--engine", choices=("eevee", "workbench", "cycles"), default="eevee")
    blender.add_argument("--resolution", default="1280x720")
    blender.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    serve = commands.add_parser("serve", help="REST API indítása")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def hour_of_day(text):
    hours, _, minutes = text.partition(":")
    value = int(hours) + int(minutes or 0) / 60.0
    if not 0 <= value < 24:
        raise argparse.ArgumentTypeError("az idő ÓÓ:PP formájú legyen")
    return value


def run_train_flock(args):
    from movingbirds.ml import flock_train
    from movingbirds.net import create_session

    rounds = flock_train.DAGGER_ROUNDS if args.dagger_rounds is None else max(0, args.dagger_rounds)
    _, details = flock_train.train(create_session(), args.cache_dir, args.seed, dagger_rounds=rounds, evaluate=not args.skip_evaluation)
    print("\n".join(flock_train.describe(details)))
    print(f"Modell: {flock_train.model_path(args.cache_dir)}")


def run_journey(args):
    if not BIRDS_RANGE[0] <= args.birds <= BIRDS_RANGE[1] or not 5.0 <= args.radius <= 60.0:
        raise ValueError(f"A --birds {BIRDS_RANGE[0]}–{BIRDS_RANGE[1]}, a --radius 5–60 km legyen")
    if (args.lat is None) != (args.lon is None):
        raise ValueError("A --lat és a --lon együtt adható meg")
    if not 7.0 <= args.time <= 17.0:
        raise ValueError("Az indulás 07:00 és 17:00 között legyen (a gólyák nappal vonulnak)")
    from movingbirds.ml import journey

    cache = journey.prepare(args.cache_dir, args.date, args.time, args.birds, args.radius * 1000.0, args.lat, args.lon,
                            args.terrain_resolution)
    print("\n".join(journey.describe(cache)))
    print(f"Vándorlás: {args.cache_dir / config.JOURNEY_CACHE_FILE} – megnyitás: python -m movingbirds blender")


def worker_command(cache_dir):
    return [sys.executable, "-m", "movingbirds", "journey-worker", "--cache-dir", str(Path(cache_dir).resolve())]


def run_blender(args):
    if args.background and not (args.render or args.still or args.save):
        raise ValueError("Háttérmódban add meg, mi legyen az eredmény: --render, --still vagy --save")
    if args.background and not args.goal:
        raise ValueError("Háttérmódban add meg a célt: --goal X Y (méter a pihenőhelytől, kelet / észak)")
    cache_path = args.cache_dir / config.JOURNEY_CACHE_FILE
    if not cache_path.exists():
        raise ValueError(f"Nincs vándorlási jelenet: {cache_path} – futtasd előbb: python -m movingbirds journey")
    blender = launcher.find_blender(args.blender)
    if blender is None:
        raise ValueError("Nem találom a Blendert – add meg a --blender kapcsolóval vagy a BLENDER_PATH változóval")
    options = [
        "--engine", args.engine,
        "--resolution", args.resolution,
        "--seed", args.seed,
        "--journey-camera", args.camera.upper(),
        "--worker", json.dumps(worker_command(args.cache_dir)), "--worker-cwd", PROJECT_ROOT,
        "--journey-seconds", args.journey_seconds,
    ]
    if args.speed:
        options += ["--speed", args.speed]
    if args.goal:
        options += ["--journey-goal", *args.goal]
    if args.frames:
        options += ["--frames", args.frames]
    for flag, path in (("--render", args.render), ("--still", args.still), ("--save", args.save)):
        if path:
            options += [flag, path.resolve()]
    command = launcher.build_command(blender, cache_path, args.background, options)
    logging.getLogger(__name__).info("Blender indítása: %s", " ".join(map(str, command)))
    return launcher.run(command)


def run_serve(args):
    import uvicorn

    from movingbirds.api import app

    app.state.cache_dir = args.cache_dir
    uvicorn.run(app, host=args.host, port=args.port)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
    try:
        if args.command == "train-flock":
            run_train_flock(args)
        elif args.command == "journey":
            run_journey(args)
        elif args.command == "journey-worker":
            from movingbirds.ml import journey

            return journey.serve(args.cache_dir)
        elif args.command == "blender":
            return run_blender(args)
        else:
            run_serve(args)
    except ValueError as error:
        print(f"Hiba: {error}", file=sys.stderr)
        return 2
    return 0
