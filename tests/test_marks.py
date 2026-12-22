import matplotlib.pyplot as plt

from plotting.marks import draw_box


def test_draw_box_covers_the_window():
    fig, ax = plt.subplots()
    draw_box(ax, 11, 3, 1, 1)                               # model 3/11, 1 step each way
    box = ax.patches[0]                                     # the shape add_patch put on the chart
    assert box.get_xy() == (9.5, 1.5)                       # bottom-left corner
    assert (box.get_width(), box.get_height()) == (3, 3)    # 3 x 3 cells
    plt.close(fig)