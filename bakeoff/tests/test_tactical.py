"""Which dispatches send units to a tactical talkgroup. Every text here is invented."""
import unittest

from bakeoff import tactical


class Rule(unittest.TestCase):
    def test_units_told_to_operate_on_a_tactical_talkgroup(self):
        for text in ("Units that operate on 7 Alpha 4, Example Foods, 100 Sample Road, building fire.",
                     "Units operate 7 Alpha 3, 100 Sample Road, house fire.",
                     "Sample Beach, water rescue, Battalion 799, operation 7 Alpha 4, box area 1402.",
                     "Units to operate on 7A8, 100 Sample Road."):
            self.assertTrue(tactical.named_in(text), text)

    def test_a_run_of_engine_companies_even_when_the_talkgroup_was_cut_off(self):
        for text in ("Engine companies 91, 92, 93, 94, 95, Tower 799, Battalion 9.",
                     "Engine Company 91, 92, and 93, Truck 799.",
                     "house fire, companies 91, [?], 93, 94, Tower 799."):
            self.assertTrue(tactical.named_in(text), text)

    def test_operate_with_the_talkgroup_lost(self):
        self.assertTrue(tactical.named_in("house fire, Rescue Squad 799, Tower 799, respond and operate."))
        self.assertFalse(tactical.named_in("Ambulance 799, respond and operate on 7 Alpha 1, box area 1402."))
        self.assertFalse(tactical.named_in("structure fire, Engine 799, respond and operate 8 Alpha 3."))

    def test_a_building_on_fire_with_a_tactical_talkgroup_needs_no_operate(self):
        self.assertTrue(tactical.named_in("On 7 Alpha 4, 100 Sample Road, house fire, Engine Company 91."))
        self.assertFalse(tactical.named_in("100 Sample Road, house fire, fire out, Engine 799, respond 7 Alpha 1."))

    def test_a_tactical_talkgroup_alone_is_not_enough(self):
        self.assertFalse(tactical.named_in("100 Sample Road, sick person, BLS, Ambulance 799, proceed 7 Alpha 4."))

    def test_an_everyday_dispatch_is_not(self):
        for text in ("", "100 Sample Road, chest pain, ALS 1, Paramedic Engine 799, 7 Alpha 1, box area 1402, 1432.",
                     "Units operate on 7 Alpha 1, 100 Sample Road, Ambulance 799.",
                     "Units operate on 7 Alpha 12, 100 Sample Road.",
                     "100 Sample Road, elevator will not operate, Engine 799, 7 Alpha 1.",
                     "Sample Company, 91 Example Road, Engine 799, proceed on 7 Alpha 1."):
            self.assertFalse(tactical.named_in(text), text)


class Label(unittest.TestCase):
    FIRE = "Units operate on 7 Alpha 4, 100 Sample Road, house fire."

    def test_a_persons_answer_wins_over_the_rule(self):
        self.assertFalse(tactical.flag({"text": self.FIRE, "fields": {"tactical": False}}))
        self.assertTrue(tactical.flag({"text": "Engine 799.", "fields": {"tactical": True}}))

    def test_without_an_answer_the_rule_reads_the_text(self):
        self.assertTrue(tactical.flag({"text": self.FIRE, "fields": {}}))
        self.assertFalse(tactical.flag({"text": "Engine 799.", "fields": {"quality": "clear"}}))

    def test_a_call_with_no_label_is_not_flagged(self):
        self.assertFalse(tactical.flag(None))


if __name__ == "__main__":
    unittest.main()
