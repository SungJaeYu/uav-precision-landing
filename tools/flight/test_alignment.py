import unittest
from types import SimpleNamespace

from alignment import DistinctAlignment, FrameOrder, ImageMailbox


ALIGNED = "Descend", "1", "aligned"
RECOVERED = "Align", "0", "observation_recovered"
MISALIGNED = "Align", "0", "misaligned"
MISSING = "Hold", "0", "missing_observation"
WAITING = "Align", "0", "awaiting_distinct_aligned_frame"


def frame(frame_id, captured_ns, *, epoch=0):
    return SimpleNamespace(run_id=1, epoch=epoch, frame_id=frame_id, captured_ns=captured_ns)


class ImageMailboxTest(unittest.TestCase):
    def test_newest_valid_callback_survives_reverse_delivery_before_snapshot(self):
        mailbox = ImageMailbox()
        latest = (frame(0, 200), 1.00, "no marker")
        older = (frame(0, 100), 1.01, "marker")
        mailbox.offer(latest, 250)
        mailbox.offer(older, 250)
        self.assertIs(mailbox.read(250, 1.02), latest)

    def test_pending_callbacks_neither_replace_current_nor_poison_valid_order(self):
        mailbox = ImageMailbox()
        far_future = (frame(0, 1000), 1.00, "bad stamp")
        next_capture = (frame(0, 200), 1.01, "clock callback behind")
        current = (frame(0, 100), 1.02, "current")
        mailbox.offer(far_future, 150)
        mailbox.offer(next_capture, 150)
        mailbox.offer(current, 150)
        self.assertIs(mailbox.read(150, 1.03), current)
        self.assertIs(mailbox.read(200, 1.04), next_capture)
        self.assertIs(mailbox.read(1000, 1.30), next_capture)


class FrameOrderTest(unittest.TestCase):
    def test_capture_order_advances_before_detection(self):
        order = FrameOrder(run_id=1)
        self.assertIsNone(order.accept(frame(1, 100), 250, 0))
        # The next frame has no marker. Its timestamp still advances the order.
        self.assertIsNone(order.accept(frame(2, 200), 250, 0))
        self.assertEqual(order.accept(frame(3, 150), 250, 0), "non_monotonic_image_capture")
        self.assertEqual(order.accept(frame(4, 200), 250, 0), "non_monotonic_image_capture")
        self.assertIsNone(order.accept(frame(5, 201), 250, 0))

    def test_replay_and_epoch_reset(self):
        order = FrameOrder(run_id=1)
        original = frame(2, 240)
        self.assertIsNone(order.accept(original, 250, 0))
        self.assertEqual(order.accept(original, 250, 0), "reused_image")
        self.assertEqual(order.accept(frame(1, 245), 250, 0), "non_monotonic_image_id")
        self.assertEqual(order.accept(original, 250, 1), "wrong_image_epoch")
        self.assertIsNone(order.accept(frame(1, 100, epoch=1), 250, 1))


class DistinctAlignmentTest(unittest.TestCase):
    def test_recovery_frame_counts_once(self):
        gate = DistinctAlignment()
        self.assertEqual(gate.gate(MISSING, None, 0), MISSING)
        self.assertEqual(gate.gate(RECOVERED, (0, 100), 0.01), RECOVERED)
        self.assertEqual(gate.gate(ALIGNED, (0, 100), 0.01), WAITING)
        self.assertEqual(gate.gate(ALIGNED, (0, 101), 0.01), ALIGNED)
        self.assertEqual(gate.gate(ALIGNED, (0, 101), 0.01), ALIGNED)

    def test_misaligned_recovery_and_invalidation_restart_count(self):
        gate = DistinctAlignment()
        self.assertEqual(gate.gate(RECOVERED, (0, 100), 0.11), RECOVERED)
        self.assertEqual(gate.gate(ALIGNED, (0, 101), 0.01), WAITING)
        self.assertEqual(gate.gate(MISALIGNED, (0, 102), 0.11), MISALIGNED)
        self.assertEqual(gate.gate(ALIGNED, (0, 103), 0.01), WAITING)
        self.assertEqual(gate.gate(ALIGNED, (0, 104), 0.01), ALIGNED)
        gate.invalidate()
        self.assertEqual(gate.gate(ALIGNED, (0, 104), 0.01), WAITING)
        self.assertEqual(gate.gate(ALIGNED, (0, 105), 0.01), WAITING)
        self.assertEqual(gate.gate(ALIGNED, (0, 106), 0.01), ALIGNED)
        self.assertEqual(gate.gate(ALIGNED, (1, 100), 0.01), WAITING)
