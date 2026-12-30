# Preliminary dataset audit

Counts below come from the downloaded releases and decoded original crops.

| dataset   |   records |   decoded |   unmapped |   classes |   extra_byte_copies |   extra_pixel_copies |   eligible |
|:----------|----------:|----------:|-----------:|----------:|--------------------:|---------------------:|-----------:|
| ism       |     20000 |     20000 |          0 |        12 |                  22 |                   22 |      19998 |
| pvf       |      5579 |      5579 |          0 |        10 |                   7 |                    7 |       3401 |

## Native and binary labels

| dataset   | cls                    |   label | category                      |   records |
|:----------|:-----------------------|--------:|:------------------------------|----------:|
| ism       | Cell                   |       1 | thermal symptom               |      1877 |
| ism       | Cell-Multi             |       1 | thermal symptom               |      1288 |
| ism       | Cracking               |       1 | physical damage               |       940 |
| ism       | Diode                  |       1 | electrical finding            |      1499 |
| ism       | Diode-Multi            |       1 | electrical finding            |       175 |
| ism       | Hot-Spot               |       1 | thermal symptom               |       249 |
| ism       | Hot-Spot-Multi         |       1 | thermal symptom               |       246 |
| ism       | No-Anomaly             |       0 | healthy                       |     10000 |
| ism       | Offline-Module         |       1 | electrical or thermal finding |       827 |
| ism       | Shadowing              |       1 | external condition            |      1056 |
| ism       | Soiling                |       1 | external condition            |       204 |
| ism       | Vegetation             |       1 | external condition            |      1639 |
| pvf       | Debris cover           |       1 | external condition            |       410 |
| pvf       | bottom dirt            |       1 | external condition            |       377 |
| pvf       | break                  |       1 | physical damage               |       131 |
| pvf       | healthy panel          |       0 | healthy                       |      1519 |
| pvf       | hot cell               |       1 | thermal symptom               |       946 |
| pvf       | junction box heat      |       1 | thermal symptom               |       800 |
| pvf       | shadow                 |       1 | external condition            |       303 |
| pvf       | short circuit panel    |       1 | electrical fault              |       427 |
| pvf       | string short circuit   |       1 | electrical fault              |        71 |
| pvf       | substring open circuit |       1 | electrical fault              |       595 |

Class 1 means an annotated anomaly. The category column distinguishes damage, electrical findings, thermal symptoms, and external conditions. A hot region alone does not establish irreversible damage.

## Image compatibility

| dataset   | encoding   | mode   | bits      | colored   | palette   |   images |
|:----------|:-----------|:-------|:----------|:----------|:----------|---------:|
| ism       | JPEG       | L      | (8,)      | False     | False     |    20000 |
| pvf       | TIFF       | RGB    | (8, 8, 8) | True      | False     |     5579 |

- ISM has 1 native sizes. Width 24–24 px, height 40–40 px, width/height 0.600–0.600.
- PVF has 1734 native sizes. Width 20–170 px, height 26–212 px, width/height 0.455–3.026.

ISM metadata supplies a path and anomaly class for each crop. No official partition or panel/site key is supplied. The release table overcounts Cracking by 1, Hot-Spot by 2, Hot-Spot-Multi by 1, Offline-Module by 1 and Soiling by 1. The archive totals 20,000. ISM uses an image-level split constrained by verified duplicates. Repeated physical panels across unlinked images remain possible.

PVF original TIFFs supply rendered RGB values. Preserve color and replicate ISM grayscale into three channels. The data do not establish a conversion from pixel values to physical temperatures. Each resized version has the same 5,579 unique crop IDs. In the 112 x 112 version, 994 crop paths change folder relative to the originals. The two resized PVF versions are indexed separately and omitted from the model inputs. See pvf_variants.csv.

## Official PVF partition and source-frame investigation

The official folders contain 5,025 training and 554 test originals. Parsing the full capture timestamp, frame number and thermal suffix gives 1,236 candidate frames. 396 identifiers occur in both folders, covering 2,178 training and 526 test crops.

For every candidate, compare the full native TIFF coordinate reference, pixel scales and fractional grid origin. Require both offsets to be integral within 0.0001 pixel. Compare the grid against other frame identifiers on the same acquisition date. Where rectangles intersect, compare textured RGB regions of at least 64 shared pixels exactly, after removing border-connected pure-black exterior fill from each crop. No overlap of valid content gives no pixel evidence. A matching capture ID plus a distinctive grid or exact textured overlap corroborates the relationship. Conflicting textured pixels leave a group unresolved. Adjacent crops from one exposure can depict different modules.

|                                                  |   train |   test |
|:-------------------------------------------------|--------:|-------:|
| ('distinctive native grid and capture ID', True) |    2171 |    525 |
| ('identical textured overlap', True)             |       7 |      1 |

Corroborated 396 of 396 candidate frames. Number of cross-folder pairs with identical textured overlap: 1. Number with conflicting textured overlap: 0. The evidence CSV records paths, control counts, pixel comparisons and decisions.

Each candidate had 1 to 345 other same-day frame IDs for comparison. The number sharing the candidate grid was 0 across comparisons. 241 intersecting crop pairs had insufficient shared foreground texture. Full parent exposures are unavailable, so the remaining attribution relies on the capture ID and independent grid evidence.

Frame `DJI_20230227163409_0290_T` supplies a concrete example. Official train and test crops share 5,400 identical textured foreground pixels. [View the original crop pair](../figures/pvf_frame_overlap.png).

The corrected split retains the official test cohort and removes corroborated related training crops before group-stratified validation.

5579 originals carry a parsed projected CRS. The authors report eight plants. Frame grouping establishes no plant-level or panel-level independence. Dates or coordinates alone do not identify a plant.

## Persistent splits and duplicate checks

|                     |   healthy |   anomaly |
|:--------------------|----------:|----------:|
| ('ism', 'excluded') |         1 |         1 |
| ('ism', 'test')     |      1001 |      1001 |
| ('ism', 'train')    |      7995 |      8002 |
| ('ism', 'val')      |      1003 |       996 |
| ('pvf', 'excluded') |       485 |      1693 |
| ('pvf', 'test')     |       151 |       403 |
| ('pvf', 'train')    |       783 |      1758 |
| ('pvf', 'val')      |       100 |       206 |

The evidence table contains 17 perceptual candidates screened at 64-bit pHash distance 0 or 1. Only equal-size textured images (RGB standard deviation ≥12) with maximum native channel difference ≤2 and mean difference ≤0.25 are joined as near-duplicates. Matching decoded RGB hashes are grouped separately. This conservative screen can miss transformed relatives. Cross-collection copies and binary conflicts are excluded. See duplicate_evidence.csv and exclusions.csv.

1 perceptual candidate passed native-pixel confirmation. In ISM a near-identical crop appeared as Diode (1448.jpg) and No-Anomaly (16999.jpg). Their maximum grayscale difference was 2/255, with a mean of 0.205/255. Both were excluded. The release-layout CSV compares original archive entries with extracted files and ISM metadata paths.

## Provenance and reproduction

- ISM revision `88e2d1febbcefe401c17ec80b8973f36a02a1653`, SHA-256 `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`, 15,495,990 bytes. [Archive](https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/88e2d1febbcefe401c17ec80b8973f36a02a1653/2020-02-14_InfraredSolarModules.zip)
- PVF revision `bcd83ff3b3c0d61d58d3abb36328e9ff3dcc02b6`, SHA-256 `5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189`, 165,094,105 bytes. [Archive](https://media.githubusercontent.com/media/wangbobby1026/PVF-Dataset/bcd83ff3b3c0d61d58d3abb36328e9ff3dcc02b6/PVF-10.zip)

ISM comes from Raptor Maps aerial thermal inspections, with an MIT notice in the release. PVF-10 permits noncommercial PV fault research and requires citation. Commercial use needs a written license. [ISM release](https://github.com/RaptorMaps/InfraredSolarModules) · [PVF-10 license](https://github.com/wangbobby1026/PVF-Dataset/blob/master/LICENSE.md) · [Wang et al., Applied Energy, 2024](https://doi.org/10.1016/j.apenergy.2024.124187)
