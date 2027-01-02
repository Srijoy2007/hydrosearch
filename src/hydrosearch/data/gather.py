import argparse
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from .fetch import DATA, SOURCES, Source, bring

SPARE = 10_000_000_000      #NOTE: bytes free
UMDD_FILES = (
    ("images_1206_freemove.zip", 148_677_541, "41c46d97ca7a13f5373b4c796f52ea6e"),
    ("images_1206_freemove_2.zip", 268_194_522, "61e1b8408544b7a53ee83cb2b681ebe5"),
    ("images_1206_mmove.zip", 296_764_739, "2a167e9f51016c68c093d83f8a2d76e2"),
    ("images_1206_motion_1-1.zip", 126_411_941, "6f72ade34fa13d41b9c51aa82fedd271"),
    ("images_1206_motion_2-1.zip", 102_446_030, "da143a741f9e9b1c16ef9d90f100322f"),
    ("images_1206_motion_3-1.zip", 66_127_620, "b3663fed3e232916d03399fe73ad7ee9"),
    ("images_1206_motion_4-1.zip", 204_569_136, "748f7ea63862f6c1e2a23b1b8c435fbb"),
    ("images_1206_motion_5-1.zip", 63_397_987, "ff68a78c9b84bc1efa7c5cc13111ad82"),
    ("images_1206_motion_6-1.zip", 64_931_393, "ba322c589a4a357551578c21c3f033fc"),
    ("images_1206_motion_7-1.zip", 227_566_045, "842adfd4a69f8a2b0cd6dbdb3106720b"),
    ("images_1206_motion_8-1.zip", 324_163_813, "71fe6f2b2983d6bf06791f46c7dd946a"),
    ("images_1206_wavemove.zip", 189_120_048, "3ccc2beacc9818c9676fc76db8c55a8f"),
    ("images_1207_line1.zip", 215_341_835, "d5826c2ced64766b75780d9b68e80013"),
    ("images_1207_line2.zip", 158_424_225, "2c2868c2094f68f200de50e3d517734e"),
    ("images_1207_line3.zip", 85_547_755, "ce42c7dc64bf297c417e53d2e2954a56"),
    ("images_1207_motion12.zip", 242_749_388, "c45dd5d2567d1121c5d69d64aade5201"),
    ("images_1207_motion8-1.zip", 118_446_573, "b6a66eff4a73b05284feabe9fc5f1a1d"),
    ("four_sensor_sets.csv", 1_913_326, "41939a5ef18a0d348e262cdbeb21abe5"),
    ("sonar_frames.csv", 807_983, "59284998267a094b080a6c5e49f92257"),
    ("sonar_pose_tank_frame_by_day.json", 698, "8d07b35c9f8e0cad6ceff12edb145868"),
)

SWIMMER_FILES = (
    ("swimmer", "2012_07_08_14_22_21.avi", 33_567_606,
     "e6563dbe04c039132c0b72670ae151be30b73ad0b06d16579de979f86bdfe29a"),
    ("swimmer", "2012_07_08_14_24_37.avi", 41_573_402,
     "27d82829df90db736e69dfb8dd685290663183a8e07d68b46f89564f76bad9a8"),
    ("swimmer", "2012_07_08_14_26_52.avi", 39_001_948,
     "8f26f4413e2b886deb55cc359c63b79b0a18f6b561109ff90eb2ef5d01d01f9e"),
    ("swimmer", "2012_09_28_16_11_19.avi", 4_933_900,
     "0c5ba0e8c762298ff2ac98da4efd209ff665c63caacfe9109d4000bae6cf30c4"),
    ("swimmer", "2012_09_28_16_13_09.avi", 14_745_772,
     "54ff8435efcde0a69de5859d49f4a45c5ab18ce6c35980e36fc3e56ebcb99275"),
    ("swimmer", "2012_09_28_16_14_02.avi", 7_969_032,
     "889870b27dcab82b90093538307b1457f9afd7d23637673a52709d338476ce5b"),
    ("swimmer", "2012_09_28_16_15_28.avi", 15_473_124,
     "a0814d27924bab509c9832779ea1ec8fc33071406de79058d0632f46cd98181a"),
    ("diver", "2014_01_24_14_33_41.avi", 602_054,
     "b40f4e6a23aa093a5d238db5c987213d980f8b46e6e3fe5a04fbd125cd8241ff"),
    ("diver", "2014_01_24_14_36_03.avi", 9_126_044,
     "59683d3f9f493afc1984c955c84f34139ff14d396ccec1a08de0d457b45f40f8"),
    ("diver", "2014_01_24_14_46_09.avi", 949_494,
     "584c8212afd92360ea66c5084e6f02fe9aedc7bbc50032f42f4ab6b4d9dac850"),
    ("diver", "2014_01_24_14_46_23.avi", 5_349_142,
     "d4960b0f39a2aecde1e360260021cae9e092bc971018c1b89834e23beafc4e72"),
    ("diver", "2014_01_24_14_47_11.avi", 235_392,
     "e623134cbd8f4d00a63a0f73a09d531ed91aa58af80566afbf04ce99845f459b"),
    ("diver", "2014_01_24_14_47_19.avi", 6_892_392,
     "98dd386b36fe02e573b6317bc79d95e85e5720b266ed40494fa4a963aea5c3f8"),
    ("diver", "2014_01_24_14_48_17.avi", 1_935_996,
     "d4df614c4488251e7fc28d3a19e9e598e3800943f9c43c647e354576f5186a0d"),
    ("diver", "2014_01_24_14_49_12.avi", 8_040_896,
     "f7a2775906c9cb2ab3d7c28de80d05e61c0a776010b461ec915b8a4e0dc842bc"),
    ("diver", "2014_01_24_14_50_49.avi", 793_834,
     "c6be1a2482f1723d4359a51362d547f13c4f94e25ee2a60b2e7b0ee92e62b5fc"),
    ("diver", "2014_01_24_15_17_57.avi", 2_225_508,
     "323b9a0a77aaf2ca6a0d3ae56cc2be270bca9bebab9f9f8fb021292167835fa6"),
    ("diver", "2014_01_24_15_19_58.avi", 2_630_102,
     "62f1f67058b6c140a2f4521317540209dfce321151c7966c679f910dcd5e09a7"),
    ("diver", "2014_01_24_15_20_19.avi", 10_841_050,
     "7df88c012fa4973562f47018d6b54cdb3d4d22d81885f76556431b08ad16dd4f"),
    ("diver", "2014_01_24_15_22_20.avi", 2_349_704,
     "a5aa943c067fca21382d5bb232cac06a4105096b62ff7a4950553736f99ba296"),
    ("diver", "2014_01_24_15_22_46.avi", 2_864_236,
     "14dc3b0ae3e7ccf9066e82c4976e80b7783dffa9bfa2557ec9c8322d7859e937"),
    ("diver", "2014_01_24_15_23_18.avi", 5_353_884,
     "7cf3b8afdaabae04ced85b8630023c8da6e78588d27b73f24b185a129bc37514"),
    ("diver", "2014_01_24_15_24_06.avi", 5_918_382,
     "79587a205f2e9d3b6f4de0c079923c31b0b1e885b5cf838265e926ceceda786b"),
    ("diver", "2014_01_24_15_24_44.avi", 12_105_826,
     "f099f5195f11d07acd8540e0595617cc5415e040b6dd07507b1d3178ff9736d6"),
    ("diver", "2014_01_24_15_27_45.avi", 1_573_570,
     "60c552504a8c242af310d991ded4ac9d405a4e632d45baf33face02f7714af42"),
    ("diver", "2014_01_24_15_28_05.avi", 1_116_980,
     "b2a137f71864f8beff18d773c98a4bf6710e748158f486610afad02ff548c53c"),
    ("diver", "2014_01_24_15_28_23.avi", 3_551_360,
     "3eae65d6f2daac93b80d489b4162d673e6d7f5d3fd5d446d28821015aa25f724"),
    ("diver", "2014_01_24_15_29_18.avi", 3_375_850,
     "841e2e9bb4655e45174412248951e687f8520bf624ed15c76cb88a2e6ecf45ad"),
)


@dataclass(frozen=True)
class Set:
    about: str
    people: bool
    sources: tuple
    wanted: str     #NOTE: inside zips


def zenodo(record, name, size, md5, folder, licence):
    return Source(url=f"https://zenodo.org/api/records/{record}/files/{name}/content",
                  path=f"raw/{folder}/{name}", size=size, checksum=f"md5:{md5}",
                  page=f"https://zenodo.org/records/{record}", licence=licence)


def swimmer(place, name, size, sha256):
    page = "https://huggingface.co/datasets/syllogismrxs/" + SWIMMERS[place]
    return Source(url=f"{page}/resolve/main/{name}", path=f"raw/swimmers/{place}_{name}", size=size,
                  checksum=f"sha256:{sha256}", page=page,
                  licence="CC BY-NC 4.0, no commercial use. Credit DeMarco, West and Howard.")


SWIMMERS = {"swimmer": "Lake-Swimmer-2D-Imaging-Sonar-Dataset",
            "diver": "2014-01-24-ME-sonar-only-diver"}
UMDD = "CC BY-NC 4.0, no commercial use. Credit Oh, Sung, Park, Cho, Jin, Kang and Hur."
LITTER = "CC BY 4.0. Credit INESC TEC."
SETS = {
    "victims": Set(
        "victims, boats and planes with boxes, Oculus M1200d", True,
        (Source(url="https://media.githubusercontent.com/media/XingYZhu/"
                    "Forward-looking-Sonar-Detection-Dataset/master/FLS_Detection_Dataset.zip",
                path="raw/fls_victims.zip", size=316_317_576,
                checksum="sha256:9e35e975eb4586fdc8d34b8607a56a4bffdfd36966e4cc79fe064fb551707c44",
                page="https://github.com/XingYZhu/Forward-looking-Sonar-Detection-Dataset",
                licence="NONE STATED, only 'for academic research'. Private use only."),),
        r"/(JPEGImages|Annotations)/"),
    "basin": Set(
        "divers in the Bremen tank, no labels, Gemini 720i and Oculus M1200d", True,
        (SOURCES["pairs_basin_1"], SOURCES["pairs_basin_2"]), r"/sonar/|samples\.csv$"),
    "umdd": Set(
        "a diver in a Korean tank, position known, Oculus M750d", True,
        tuple(zenodo(23877440, *file, "umdd", UMDD) for file in UMDD_FILES), r"(^|/)sonar/"),
    "swimmers": Set(
        "videos of a swimmer in a lake and a diver in a tank, no labels, BlueView", True,
        tuple(swimmer(*file) for file in SWIMMER_FILES), ""),
    "litter": Set(
        "ten kinds of litter in a Portuguese harbour with boxes, Kongsberg M3", False,
        (zenodo(23601024, "annotations_navigation.zip", 11_511_257,
                "93a19ae80e122e05b9527e7d4a306ace", "litter", LITTER),
         zenodo(23601024, "polar.zip", 7_578_342_306,
                "0c02bf54cf0fa5b15142db77d5b21f71", "litter", LITTER)),
        r"^polar/|/polar_labels/|data_config"),
}


#NOTE: only sonar files
def take(archive, wanted, folder):
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir() or not re.search(wanted, item.filename):
                continue
            path = PurePosixPath(item.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in item.filename:
                raise ValueError(f"unsafe path in {archive.name}: {item.filename}")
            target = folder / path
            if target.exists() and target.stat().st_size == item.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            half = target.with_name(target.name + ".new")
            half.write_bytes(z.read(item))
            half.replace(target)


def gather(name, data=DATA):
    folder = data / "more_sonar" / name
    folder.mkdir(parents=True, exist_ok=True)
    for source in SETS[name].sources:
        path = bring(source, data)
        if path.suffix == ".zip":
            take(path, SETS[name].wanted, folder)
        else:
            shutil.copy2(path, folder / path.name)
    return count(folder)


def count(folder):
    return sum(path.suffix in (".png", ".jpg", ".avi") for path in folder.rglob("*"))


def missing(name, data=DATA):
    return sum(s.size for s in SETS[name].sources if not (data / s.path).exists())


def main():
    parser = argparse.ArgumentParser(description="Download open sonar pictures from other places")
    parser.add_argument("names", nargs="*", metavar="set", help=f"any of {', '.join(SETS)}")
    parser.add_argument("--list", action="store_true", help="only show the sets")
    args = parser.parse_args()
    names = args.names or list(SETS)
    if unknown := set(names) - set(SETS):
        parser.error(f"no set called {', '.join(unknown)}")

    for name in names:
        chosen = SETS[name]
        print(f"{name}: {chosen.about}\n  {missing(name) / 1e9:.1f} GB to download\n"
              f"  licence: {chosen.sources[-1].licence}\n  from {chosen.sources[-1].page}")
    if args.list:
        return
    #NOTE: zips and pictures
    needed = 2 * sum(missing(name) for name in names) + SPARE
    if shutil.disk_usage(DATA).free < needed:
        raise SystemExit(f"this needs {needed / 1e9:.0f} GB of free disk")

    totals = {}
    for name in names:
        totals[name] = gather(name)
        print(f"{name}: {totals[name]:,} sonar pictures or videos", flush=True)
    people = sum(total for name, total in totals.items() if SETS[name].people)
    print(f"{sum(totals.values()):,} in all, {people:,} from sets with people")


if __name__ == "__main__":
    main()
