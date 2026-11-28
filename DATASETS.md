# Indian data and models: what is used, what is not

Everything below is pulled in by one script, `tools/build_all.py`. Licences are listed for information; they were not used to exclude anything except sets that would not work.

"Checked" means I read the model or dataset page. Nothing here has been downloaded or run, because the workspace this was built in could not reach Hugging Face. Each model also reports accuracy only on its own authors' validation images, not on your streets.

## Used by Marg

| What | Covers | Source | Licence | How it gets into the app |
|---|---|---|---|---|
| IISc UVH-26 YOLO11-S | Auto-rickshaw, two-wheeler, car types, bus, truck on Indian roads | [iisc-aim/UVH-26](https://huggingface.co/iisc-aim/UVH-26) | Apache-2.0 (model cards) | `convert_india_models.py --only uvh26` |
| SadakVision | Pothole, manhole, garbage (cracks ignored). Reported mAP50 0.63 (small) to 0.77 (medium) | [devyansh99/sadakvision-weights](https://huggingface.co/devyansh99/sadakvision-weights) | MIT | `--only potholes` (`--pothole-size m` for the bigger one) |
| PotholeNet-V1 | Pothole, road damage, garbage. 23k Indian street images, reported mAP50 0.86 | [Vansh180/PotholeNet-V1](https://huggingface.co/Vansh180/PotholeNet-V1) | MIT (stated only in its citation block) | `--only potholenet` |
| Open Images V7 YOLOv8 | Doors, stairs, cabinets, couches, beds, cattle, bins (generic, not India-specific) | Ultralytics | AGPL-3.0 | `--only oiv7` |
| ThirdEye Labs Indian road dataset | **Person, rider, auto-rickshaw, animal**, vehicles. 645k frames, 210 GB, boxes for 12 classes | [thirdeyelabs/indian-road-dataset](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset) | CC BY 4.0 (credit ThirdEye Labs) | `train_thirdeye.py` trains a small model from a sample of it on free Colab |
| Obstacle-Detection-Dataset-YOLO | **Stairs, poles, manholes, dustbins, benches, traffic cones, chairs, dogs**. 24k images, 25 classes, YOLO format. Photographed in Canadian and Iranian cities, so **not Indian** | [Abtinzandi/Obstacle-Detection-Dataset-YOLO](https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO) | MIT (its Roboflow sources keep their own licences) | `train_obstacles.py` |
| Mendeley Indoor Object Detection | Door, shelf, table, chair, bin, fire extinguisher, human. 12.7k images. Where it was collected is not stated, so not confirmed Indian | [data.mendeley.com/datasets/3ggxwf2vpr](https://data.mendeley.com/datasets/3ggxwf2vpr/2) | CC BY 4.0 | Download, unzip, `train_obstacles.py --extra folder` |
| Mendeley Obstacles for the Visually Impaired | Pole, fence, bump, hole on pedestrian paths | [data.mendeley.com/datasets/xwhnp82rhk](https://data.mendeley.com/datasets/xwhnp82rhk/1) | CC BY 4.0 | same, `--extra` |
| Scene scanner (OWL-ViT) and YOLO-World | Any words you type (pushcart, steel almirah, stray cow) | Hugging Face / Ultralytics | see their cards | Built in or `--only world-street world-indoor` |

The ThirdEye route matters most: it is the only large, openly licensed source I found that labels **pedestrians and stray animals** on Indian roads, which UVH-26 does not.

## Found but not used (and why)

| Dataset | Why not |
|---|---|
| IDD (IIIT Hyderabad) and DriveIndia | Need registration or a download I could not verify. ThirdEye covers the same classes openly. |
| RDD2022 India part, IndiaRDD2022, RDD-India | Road-damage labels. SadakVision and PotholeNet already cover potholes. |
| Roboflow Universe sets (stairs, footpath, obstacles, Indian roads) | Several exist, for example [Pothole & Stair](https://universe.roboflow.com/devansh2205/pothole-stair_detection) and [stairs for blind](https://universe.roboflow.com/blindassist/stairs-for-blind). Downloading needs a free Roboflow account, and each set has its own licence and quality. Worth adding for stairs once you check them. |
| Cattle models on Hugging Face (for example CowcatcherAI) | Farm and barn images, not Indian streets. Stray cows are better covered by ThirdEye's "animal" class. |
| StreetAnimalTriageAI | Dogs, cats, cows, sheep, Apache-2.0, but the card gives no training data, no India link and no weight file names. |

## The four gaps, and what was done

| Gap | What was done | What is still true |
|---|---|---|
| **Open drains** | Found one open set: Roboflow [drain overflow](https://universe.roboflow.com/chaitanya-kharche/drain-overflow) (MIT; open drainage, open manhole, overflowing drains). `train_obstacles.py --extra` maps it to "open drain" and "open manhole". Closed and fake manholes are left out on purpose. | Its country and size are not stated, and you must export it yourself (free Roboflow account). Treat open-drain detection as weak until you see its score. |
| **Stairs up or down** | No open dataset labels direction. Instead the app never guesses: for stairs it says "Stairs ahead. Up or down is not known. Use your cane." Open drains and potholes say "Use your cane", an open manhole says "Do not step forward". | A phone camera alone cannot reliably see a drop. Direction needs a depth sensor or your own labelled data. |
| **Indian indoor objects** | Added the Mendeley [Synthetic Indoor](https://data.mendeley.com/datasets/nnph98d3kc/2) set (sofa, basket bin, human, table, chair, door; CC BY 4.0) alongside the other indoor sets, and widened the typed-word scanner list (ceiling fan, pedestal fan, water drum, mattress, floor mat, pooja shelf, school bag). | None of these datasets is confirmed Indian, and the synthetic one is not real photos. Water coolers, gas cylinders and glass doors still depend on the typed-word scanner. No open Indian indoor dataset exists that I could find. |
| **Stairs photo set** | Rejected (384 images from 32 photos, no licence, yes/no only). Roboflow stairs sets such as [stairs for blind](https://universe.roboflow.com/blindassist/stairs-for-blind) can be added with `--extra` after you check their licence. | Their licences and sizes are unchecked. |
