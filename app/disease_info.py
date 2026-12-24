"""Agronomic reference notes for the ten classes the model predicts.

This is decision-support content only. It is deliberately generic: varietal
resistance, local pathogen races and approved chemistries differ by country,
so the UI always points the user back to a local extension officer before
any spray decision.
"""

from __future__ import annotations

from typing import Any

# kind      -> Bacterial | Fungal | Viral | Insect pest | Healthy
# severity  -> Low | Moderate | High  (typical yield impact if left untreated)

DISEASE_INFO: dict[str, dict[str, Any]] = {
    "bacterial_leaf_blight": {
        "label": "Bacterial Leaf Blight",
        "agent": "Xanthomonas oryzae pv. oryzae",
        "kind": "Bacterial",
        "severity": "High",
        "summary": (
            "One of the most damaging rice diseases in irrigated and rainfed "
            "lowland systems. Spreads fast through wounded leaves after storms "
            "or heavy irrigation."
        ),
        "symptoms": [
            "Water-soaked streaks starting at the leaf tip or margin.",
            "Streaks turn yellow, then straw-white, with wavy edges.",
            "Milky bacterial ooze on young lesions in early morning.",
            "Seedling stage collapse (kresek) — leaves wilt and dry out.",
        ],
        "causes": [
            "Bacteria enter through wounds and leaf pores.",
            "Favoured by 25-34 °C, high humidity and standing water.",
            "Carried by infected seed, stubble, ratoons and irrigation water.",
            "Worsened by heavy nitrogen and dense planting.",
        ],
        "management": [
            "Plant certified seed of a resistant variety where available.",
            "Split nitrogen doses; avoid a single heavy top dressing.",
            "Drain the field intermittently instead of keeping it flooded.",
            "Remove and destroy infected stubble and weed hosts after harvest.",
        ],
    },
    "bacterial_leaf_streak": {
        "label": "Bacterial Leaf Streak",
        "agent": "Xanthomonas oryzae pv. oryzicola",
        "kind": "Bacterial",
        "severity": "Moderate",
        "summary": (
            "Often confused with bacterial leaf blight, but the lesions run "
            "as narrow translucent streaks between the leaf veins rather than "
            "spreading inward from the margin."
        ),
        "symptoms": [
            "Fine, dark-green to yellow-brown streaks between leaf veins.",
            "Streaks look translucent when held up to the light.",
            "Tiny amber bacterial beads on the streak surface.",
            "Severely hit leaves turn yellow-brown and dry from the tip.",
        ],
        "causes": [
            "Bacteria enter through stomata and small mechanical wounds.",
            "Warm, wet, windy weather drives leaf-to-leaf spread.",
            "Survives on infected seed and crop residue between seasons.",
        ],
        "management": [
            "Use clean, certified seed and treat seed before sowing.",
            "Keep nitrogen balanced; excess pushes soft, susceptible growth.",
            "Avoid working in the field when the canopy is wet.",
            "Rotate and plough in residue to break the carry-over cycle.",
        ],
    },
    "bacterial_panicle_blight": {
        "label": "Bacterial Panicle Blight",
        "agent": "Burkholderia glumae",
        "kind": "Bacterial",
        "severity": "High",
        "summary": (
            "A grain-filling disease that shows up late, when the panicle is "
            "already forming. Losses come from blanked and discoloured grain "
            "rather than from leaf damage."
        ),
        "symptoms": [
            "Panicles stay upright because the grains are empty.",
            "Grain husks discolour — pale straw with a dark brown border.",
            "Florets abort, giving patchy, poorly filled panicles.",
            "Sheath rot symptoms may appear alongside it.",
        ],
        "causes": [
            "Hot nights (above ~26 °C) during flowering and grain filling.",
            "Seed-borne bacteria carried into the next crop.",
            "High nitrogen and dense, humid canopies.",
        ],
        "management": [
            "Sow so that flowering avoids the hottest part of the season.",
            "Use clean seed from a disease-free field.",
            "Cut back late nitrogen applications.",
            "Keep plant spacing wide enough for the canopy to dry.",
        ],
    },
    "blast": {
        "label": "Rice Blast",
        "agent": "Magnaporthe oryzae",
        "kind": "Fungal",
        "severity": "High",
        "summary": (
            "The most widely destructive rice fungus worldwide. It can attack "
            "leaves, the node, the collar and the neck of the panicle, and a "
            "neck infection alone can empty a whole panicle."
        ),
        "symptoms": [
            "Diamond or spindle-shaped lesions with grey centres.",
            "Lesion borders are brown to reddish; centres dry and papery.",
            "Lesions merge and kill whole leaves under pressure.",
            "Neck blast — the panicle base rots and the panicle whitens.",
        ],
        "causes": [
            "Long dew periods, leaf wetness above ~8 hours, cool nights.",
            "Spores spread by wind and splashing rain.",
            "Excess nitrogen and upland or drought-stressed soil.",
        ],
        "management": [
            "Choose a resistant variety suited to your district.",
            "Keep the field evenly moist; avoid drought stress.",
            "Apply nitrogen in splits rather than one heavy dose.",
            "Scout from tillering and act before the neck stage.",
        ],
    },
    "brown_spot": {
        "label": "Brown Spot",
        "agent": "Bipolaris oryzae",
        "kind": "Fungal",
        "severity": "Moderate",
        "summary": (
            "Usually a symptom of a stressed, poorly nourished crop. Where "
            "brown spot is widespread, soil fertility and water supply are "
            "worth checking before anything else."
        ),
        "symptoms": [
            "Oval to circular brown spots scattered over the leaf.",
            "Larger spots have a grey centre and a reddish-brown rim.",
            "Dark brown to black specks on the grain husk.",
            "Seedling blight and uneven, patchy stands.",
        ],
        "causes": [
            "Nutrient deficiency, especially potassium, silicon or nitrogen.",
            "Unpuddled, sandy or drought-prone soil.",
            "Leaf wetness of 8-24 hours with warm temperatures.",
            "Seed-borne infection carried from the previous crop.",
        ],
        "management": [
            "Correct the underlying soil nutrition — test, then amend.",
            "Keep water supply steady through the season.",
            "Use certified, treated seed.",
            "Burn or bury infected straw and stubble.",
        ],
    },
    "dead_heart": {
        "label": "Dead Heart (Stem Borer)",
        "agent": "Scirpophaga incertulas and related stem borers",
        "kind": "Insect pest",
        "severity": "High",
        "summary": (
            "Not a disease — insect damage. The larva tunnels inside the stem "
            "and cuts the growing point, so the central shoot dies while the "
            "outer leaves stay green."
        ),
        "symptoms": [
            "Central shoot dries and pulls out easily with a gentle tug.",
            "Small bore holes with frass near the base of the tiller.",
            "At panicle stage the damage shows as whitehead — an empty, white panicle.",
            "Egg masses covered in buff-coloured hairs on the leaf blade.",
        ],
        "causes": [
            "Stem borer moths laying on lush, heavily fertilised crops.",
            "Staggered planting dates that keep a continuous host available.",
            "Stubble and ratoons carrying larvae into the next season.",
        ],
        "management": [
            "Clip and destroy visible egg masses during scouting.",
            "Synchronise planting across neighbouring fields.",
            "Plough in stubble soon after harvest to expose larvae.",
            "Protect natural enemies; avoid blanket early-season sprays.",
        ],
    },
    "downy_mildew": {
        "label": "Downy Mildew",
        "agent": "Sclerophthora macrospora",
        "kind": "Fungal",
        "severity": "Low",
        "summary": (
            "Also called crazy top. An occasional, waterlogging-driven problem "
            "that distorts growth rather than spotting the leaf. It rarely "
            "spreads plant to plant once the field drains."
        ),
        "symptoms": [
            "Thickened, twisted, pale-green leaves with a leathery feel.",
            "Excessive tillering and stunted, bunched plants.",
            "Panicles deformed into leafy growth instead of grain.",
            "Patches of affected plants in the lowest part of the field.",
        ],
        "causes": [
            "Flooding or prolonged waterlogging of young seedlings.",
            "Cool, wet conditions early in crop establishment.",
            "Soil-borne spores in poorly drained ground.",
        ],
        "management": [
            "Level the field and improve drainage before sowing.",
            "Avoid flooding seedlings in the first two to three weeks.",
            "Rogue out deformed plants — they will not set grain.",
            "Rotate away from rice in chronically waterlogged pockets.",
        ],
    },
    "hispa": {
        "label": "Rice Hispa",
        "agent": "Dicladispa armigera",
        "kind": "Insect pest",
        "severity": "Moderate",
        "summary": (
            "A spiny beetle whose adults scrape the leaf surface while the "
            "grubs mine inside it. Damage looks like pale scratch marks plus "
            "blister-like tunnels on the same leaf."
        ),
        "symptoms": [
            "White parallel scratch lines along the leaf, following the veins.",
            "Irregular translucent blotches where grubs mine inside the leaf.",
            "Leaves look whitish and papery from a distance.",
            "Small black spiny beetles resting on the canopy.",
        ],
        "causes": [
            "Weedy bunds and grassy field edges hosting the beetles.",
            "High humidity with heavy nitrogen and dense shade.",
            "Continuous rice cropping with no host-free break.",
        ],
        "management": [
            "Cut infested leaf tips at peak grub damage to remove mines.",
            "Keep bunds and channels free of grassy weeds.",
            "Avoid over-fertilising with nitrogen.",
            "Hand-collect adults with a sweep net in small plots.",
        ],
    },
    "normal": {
        "label": "Healthy",
        "agent": "No pathogen or pest detected",
        "kind": "Healthy",
        "severity": "Low",
        "summary": (
            "The model found no disease or pest signature in this leaf. Keep "
            "scouting on your normal schedule — a single healthy sample is not "
            "a clean bill of health for the whole field."
        ),
        "symptoms": [
            "Uniform green blade with no lesions, streaks or scratch marks.",
            "Intact leaf margins and tip.",
            "No discolouration around the midrib.",
        ],
        "causes": [
            "Balanced nutrition and steady water supply.",
            "Good spacing, so the canopy dries after rain or dew.",
            "Clean seed and clean field sanitation.",
        ],
        "management": [
            "Keep to a weekly scouting walk across the field.",
            "Sample several plants from different patches, not just one.",
            "Log observations so you can spot a trend early.",
        ],
    },
    "tungro": {
        "label": "Rice Tungro",
        "agent": "Rice tungro bacilliform & spherical viruses",
        "kind": "Viral",
        "severity": "High",
        "summary": (
            "A virus complex carried by green leafhoppers. There is no cure "
            "once a plant is infected, so control is entirely about the vector "
            "and about removing infected plants early."
        ),
        "symptoms": [
            "Yellow to orange discolouration starting at the leaf tip.",
            "Marked stunting and reduced tillering.",
            "Interveinal rusty flecks on younger leaves.",
            "Panicles small, partly emerged and poorly filled.",
        ],
        "causes": [
            "Transmission by green leafhopper (Nephotettix spp.).",
            "Nearby infected ratoons, volunteer rice and grassy weeds.",
            "Overlapping planting dates that keep vectors in the area.",
        ],
        "management": [
            "Rogue out and destroy infected hills as soon as you see them.",
            "Plant synchronously with neighbours and keep a host-free period.",
            "Monitor leafhopper numbers with a sweep net or light trap.",
            "Use tungro-tolerant varieties where they are available locally.",
        ],
    },
}


def info_for(class_id: str) -> dict[str, Any]:
    """Return the reference card for a class, with a safe fallback."""
    return DISEASE_INFO.get(
        class_id,
        {
            "label": class_id.replace("_", " ").title(),
            "agent": "Unknown",
            "kind": "Unclassified",
            "severity": "Moderate",
            "summary": "No reference notes are available for this class yet.",
            "symptoms": [],
            "causes": [],
            "management": [],
        },
    )


def pretty(class_id: str) -> str:
    """Human-readable label for a raw class id."""
    return info_for(class_id)["label"]


# Compact labels for tight spots such as the sample-image captions.
SHORT_LABELS = {
    "bacterial_leaf_blight": "Leaf blight",
    "bacterial_leaf_streak": "Leaf streak",
    "bacterial_panicle_blight": "Panicle blight",
    "blast": "Blast",
    "brown_spot": "Brown spot",
    "dead_heart": "Dead heart",
    "downy_mildew": "Downy mildew",
    "hispa": "Hispa",
    "normal": "Healthy",
    "tungro": "Tungro",
}


def short(class_id: str) -> str:
    return SHORT_LABELS.get(class_id, pretty(class_id))
