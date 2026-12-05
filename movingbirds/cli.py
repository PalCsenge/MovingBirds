import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

from movingbirds import config
from movingbirds.blender import launcher
from movingbirds.ml import flight as flying
from movingbirds.ml import flock_train
from movingbirds.ml import journey as wandering
from movingbirds.ml import predict as forecast
from movingbirds.ml import transitions_train
from movingbirds.net import create_session
from movingbirds.sources import movebank


def build_parser():
    parser = argparse.ArgumentParser(prog="movingbirds", description="Moving Birds – a fehér gólya vándorlásának gépi tanulásos előrejelzése")
    parser.add_argument("-v", "--verbose", action="store_true", help="részletes naplózás")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="napi útvonal-modell tanítása több év GPS-nyomvonalából (scikit-learn)")
    train.add_argument("--dataset", default=",".join(movebank.MIGRATION_DATASETS),
                       help=f"vesszővel elválasztva: {','.join(movebank.MIGRATION_DATASETS)} (első alkalommal ~770 MB letöltés)")
    train.add_argument("--train-years", type=int, nargs="+", metavar="ÉV",
                       help="egymást követő tanítóévek (alap: a legkiegyensúlyozottabb két év)")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    predict = commands.add_parser("predict", help="a következő év vándorlásának jóslása és összevetése a valódi évvel")
    predict.add_argument("--year", type=int, help="a jósolt év (alap: a tanítóévek utáni év)")
    predict.add_argument("--members", type=int, default=20, help="madaranként ennyi véletlen változat")
    predict.add_argument("--seed", type=int, default=0)
    predict.add_argument("--terrain-resolution", type=int, default=256, help="domborzati rács hosszabbik oldala")
    predict.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    train_flock = commands.add_parser("train-flock", help="rajmozgás-modell tanítása a 2014-es, másodpercenként követett rajból")
    train_flock.add_argument("--dagger-rounds", type=int, default=flock_train.DAGGER_ROUNDS,
                             help="ennyi körben tanul a modell a saját elsodródásaiból (0 = kikapcsolva)")
    train_flock.add_argument("--seed", type=int, default=0)
    train_flock.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    train_transitions = commands.add_parser("train-transitions", help="fel- és leszállás tanítása a 2014-es rajból (vándorlás kattintásra)")
    train_transitions.add_argument("--seed", type=int, default=0)
    train_transitions.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    fly = commands.add_parser("fly", help="egy jósolt nap néhány perce valós léptékben, másodpercenként (flight_cache.json)")
    fly.add_argument("--bird", help="a jósolt madár nevének része (alap: aki elsőként indul ősszel)")
    fly.add_argument("--date", type=date.fromisoformat, help="a nap (ÉÉÉÉ-HH-NN, alap: az első őszi vonulási nap)")
    fly.add_argument("--time", type=hour_of_day, default=flying.DEFAULT_SOLAR_HOUR, help="helyi napidő, ÓÓ:PP (alap: 13:30)")
    fly.add_argument("--duration", type=int, default=flying.DEFAULT_SECONDS, help="ennyi másodperc (alap: 180)")
    fly.add_argument("--birds", type=int, default=flying.DEFAULT_BIRDS, help="a raj létszáma (alap: 40)")
    fly.add_argument("--seed", type=int, default=0)
    fly.add_argument("--terrain-resolution", type=int, default=1024, help="domborzati rács hosszabbik oldala")
    fly.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    journey = commands.add_parser("journey", help="vándorlás kattintásra: a terep, az időjárás és a pihenő gólyák előkészítése")
    journey.add_argument("--bird", help="a jósolt madár nevének része (alap: aki elsőként indul ősszel)")
    journey.add_argument("--date", type=date.fromisoformat, help="a nap (ÉÉÉÉ-HH-NN, alap: az első őszi vonulási nap)")
    journey.add_argument("--time", type=hour_of_day, default=wandering.DEFAULT_SOLAR_HOUR, help="indulás helyi napidőben (alap: 11:00)")
    journey.add_argument("--birds", type=int, default=wandering.DEFAULT_BIRDS, help="a raj létszáma (alap: 30)")
    journey.add_argument("--radius", type=float, default=wandering.DEFAULT_RADIUS_M / 1000.0, help="a terep fél szélessége km-ben (alap: 25)")
    journey.add_argument("--lat", type=float, help="a pihenőhely szélessége (alap: a jósolt reggeli pihenőhely)")
    journey.add_argument("--lon", type=float, help="a pihenőhely hosszúsága")
    journey.add_argument("--terrain-resolution", type=int, default=1024, help="domborzati rács hosszabbik oldala")
    journey.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    worker = commands.add_parser("journey-worker", help="a vándorlás szimulációja Blendernek (JSON-sorok a szabványos be- és kimeneten)")
    worker.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)

    blender = commands.add_parser("blender", help="a jóslat, a valós léptékű repülés vagy a kattintásos vándorlás megnyitása Blenderben")
    blender.add_argument("--prediction", action="store_true", help="áttekintő térkép a jósolt évről (prediction_cache.json)")
    blender.add_argument("--flight", action="store_true", help="valós léptékű repülés követő kamerával (flight_cache.json)")
    blender.add_argument("--journey", action="store_true", help="vándorlás kattintásra: a kijelölt célig repül a raj (journey_cache.json)")
    blender.add_argument("--camera", choices=("chase", "side", "orbit", "top"), default="chase",
                         help="repülés: a kamera helye a rajhoz képest")
    blender.add_argument("--speed", type=float, help="lejátszási sebesség, 1 = valós idő (alap: repülés 1, vándorlás 10)")
    blender.add_argument("--start", type=float, default=0.0, help="repülés: ennyi másodpercnél kezdődik a lejátszás")
    blender.add_argument("--blender", help="a Blender futtatható állománya (vagy BLENDER_PATH környezeti változó)")
    blender.add_argument("--background", action="store_true", help="felület nélkül fut, a végén kilép")
    blender.add_argument("--render", type=Path, help="animáció kirenderelése videóba (.mp4)")
    blender.add_argument("--still", type=Path, help="az utolsó képkocka kirenderelése képbe (.png)")
    blender.add_argument("--save", type=Path, help="a jelenet mentése .blend fájlba")
    blender.add_argument("--frames", type=int, help="képkockák száma (alap: a kért időszak hossza)")
    blender.add_argument("--vertical-exaggeration", type=float, default=20.0, help="áttekintő térkép: a domborzat túlzása")
    blender.add_argument("--frames-per-day", type=float, default=4.0, help="áttekintő térkép: egy nap ennyi képkocka")
    blender.add_argument("--from", dest="from_date", type=date.fromisoformat, help="áttekintő térkép: az időszak kezdete (ÉÉÉÉ-HH-NN)")
    blender.add_argument("--to", dest="to_date", type=date.fromisoformat, help="áttekintő térkép: az időszak vége")
    blender.add_argument("--show-actual", action="store_true", help="áttekintő térkép: a valódi útvonal is látszik más színnel")
    blender.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"),
                         help="vándorlás: azonnali indulás ide (méter a terep közepétől, kelet/észak)")
    blender.add_argument("--journey-seconds", type=int, default=120, help="vándorlás háttérmódban: ennyi mp-et szimulál")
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
    _, details = flock_train.train(create_session(), args.cache_dir, args.seed, args.dagger_rounds)
    print("\n".join(flock_train.describe(details)))
    print(f"Modell: {args.cache_dir / config.ML_DIRECTORY / 'flock_model.joblib'}")


def run_train_transitions(args):
    _, details = transitions_train.train(create_session(), args.cache_dir, args.seed)
    print("\n".join(transitions_train.describe(details)))
    print(f"Modell: {args.cache_dir / config.ML_DIRECTORY / 'transitions_model.joblib'}")


def run_fly(args):
    if args.duration < 10 or args.birds < 2:
        raise ValueError("A --duration legalább 10 mp, a --birds legalább 2 legyen")
    cache = flying.fly(args.cache_dir, args.bird, args.date, args.time, args.duration, args.birds, args.seed,
                       args.terrain_resolution)
    print("\n".join(flying.describe(cache)))
    print(f"Repülés: {args.cache_dir / config.FLIGHT_CACHE_FILE}")


def run_journey(args):
    if not wandering.BIRDS_RANGE[0] <= args.birds <= wandering.BIRDS_RANGE[1] or not 5.0 <= args.radius <= 60.0:
        raise ValueError(f"A --birds {wandering.BIRDS_RANGE[0]}–{wandering.BIRDS_RANGE[1]}, a --radius 5–60 km legyen")
    if (args.lat is None) != (args.lon is None):
        raise ValueError("A --lat és a --lon együtt adható meg")
    cache = wandering.prepare(args.cache_dir, args.bird, args.date, args.time, args.birds, args.radius * 1000.0, args.lat, args.lon,
                              args.terrain_resolution)
    print("\n".join(wandering.describe(cache)))
    print(f"Vándorlás: {args.cache_dir / config.JOURNEY_CACHE_FILE} – megnyitás: python -m movingbirds blender --journey")


def worker_command(cache_dir):
    return [sys.executable, "-m", "movingbirds", "journey-worker", "--cache-dir", str(Path(cache_dir).resolve())]


def run_train(args):
    _, details = forecast.train(forecast.parse_datasets(args.dataset), args.cache_dir, args.train_years, args.seed)
    print("\n".join(forecast.describe_training(details)))
    print(f"Modell: {args.cache_dir / config.ML_DIRECTORY / 'model.joblib'}")


def run_predict(args):
    if args.members < 1:
        raise ValueError("A --members legalább 1 legyen")
    cache = forecast.predict(args.cache_dir, args.year, args.members, args.seed, args.terrain_resolution)
    print("\n".join(forecast.describe_prediction(cache)))
    print(f"Jóslat: {args.cache_dir / config.PREDICTION_CACHE_FILE}")


def run_blender(args):
    if sum((args.prediction, args.flight, args.journey)) != 1:
        raise ValueError("Add meg, mit nyisson meg: --prediction (áttekintő térkép), --flight (valós léptékű repülés) "
                         "vagy --journey (vándorlás kattintásra)")
    if args.background and not (args.render or args.still or args.save):
        raise ValueError("Háttérmódban add meg, mi legyen az eredmény: --render, --still vagy --save")
    blender = launcher.find_blender(args.blender)
    if blender is None:
        raise ValueError("Nem találom a Blendert – add meg a --blender kapcsolóval vagy a BLENDER_PATH változóval")
    if args.journey:
        cache_path = args.cache_dir / config.JOURNEY_CACHE_FILE
        if not cache_path.exists():
            raise ValueError(f"Nincs vándorlási jelenet: {cache_path} – futtasd előbb: python -m movingbirds journey")
    elif args.flight:
        cache_path = args.cache_dir / config.FLIGHT_CACHE_FILE
        if not cache_path.exists():
            raise ValueError(f"Nincs repülés: {cache_path} – futtasd előbb: python -m movingbirds train-flock, majd fly")
    else:
        cache_path = args.cache_dir / config.PREDICTION_CACHE_FILE
        if not cache_path.exists():
            raise ValueError(f"Nincs jóslat: {cache_path} – futtasd előbb: python -m movingbirds train, majd predict")

    options = [
        "--vertical-exaggeration", args.vertical_exaggeration,
        "--engine", args.engine,
        "--resolution", args.resolution,
        "--frames-per-day", args.frames_per_day,
        "--camera", args.camera,
        "--start", args.start,
        "--seed", args.seed,
    ]
    if args.speed:
        options += ["--speed", args.speed]
    if args.journey:
        options += ["--worker", json.dumps(worker_command(args.cache_dir)), "--worker-cwd", PROJECT_ROOT,
                    "--journey-seconds", args.journey_seconds]
        if args.goal:
            options += ["--journey-goal", *args.goal]
    if args.frames:
        options += ["--frames", args.frames]
    for flag, day in (("--from", args.from_date), ("--to", args.to_date)):
        if day:
            options += [flag, day.isoformat()]
    if args.show_actual:
        options.append("--show-actual")
    for flag, path in (("--render", args.render), ("--still", args.still), ("--save", args.save)):
        if path:
            options += [flag, path.resolve()]
    command = launcher.build_command(blender, cache_path, args.background, options)
    logging.getLogger(__name__).info("Blender indítása: %s", " ".join(command))
    return launcher.run(command)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
        if args.command == "train":
            run_train(args)
        elif args.command == "predict":
            run_predict(args)
        elif args.command == "train-flock":
            run_train_flock(args)
        elif args.command == "train-transitions":
            run_train_transitions(args)
        elif args.command == "fly":
            run_fly(args)
        elif args.command == "journey":
            run_journey(args)
        elif args.command == "journey-worker":
            return wandering.serve(args.cache_dir)
        elif args.command == "blender":
            return run_blender(args)
        else:
            run_serve(args)
    except ValueError as error:
        print(f"Hiba: {error}", file=sys.stderr)
        return 2
    return 0
