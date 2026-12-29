from hydrosearch.data.land import read_labels


def person(image, crowd=0, kind=1):
    return {"image_id": image, "category_id": kind, "iscrowd": crowd, "bbox": [10, 20, 30, 40]}


def test_only_photos_with_every_person_boxed_are_used():
    coco = {"images": [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 200}
                       for i in range(5)],
            "annotations": [person(0), person(1, crowd=1), person(2, kind=18),
                            *[person(3)] * 21]}
    lines = read_labels(coco)
    assert [x["file"] for x in lines] == ["val/0.jpg", "train/2.jpg", "train/4.jpg"]
    assert [x["boxes"] for x in lines] == [[[0.1, 0.1, 0.4, 0.3]], [], []]
