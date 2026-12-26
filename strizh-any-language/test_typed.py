"""python -m unittest test_typed"""
import random
import unittest

from typed import TABLES, back, typed


class Typed(unittest.TestCase):
    def test_fixed_spelling(self):
        self.assertEqual(typed("hy", "Որտե՞ղ է գտնվում Մատենադարանը"), "Ortegh e gtnvum Matenadarany")
        self.assertEqual(typed("ka", "სად მდებარეობს სვეტიცხოველი"), "sad mdebareobs svetitskhoveli")
        self.assertEqual(typed("kk", "Байтерек қай қалада орналасқан"), "Байтерек кай калада орналаскан")
        self.assertEqual(typed("uz", "Registon qaysi shaharda joylashgan"), "Регистон қайси шаҳарда жойлашган")

    def test_back(self):
        self.assertEqual(back("ka", "sad mdebareobs"), "სად მდებარეობს")
        self.assertEqual(back("uz", "Регистон қайси шаҳарда"), "Registon qaysi shaharda")
        self.assertIsNone(back("kk", "кай калада"))

    def test_random_spelling_repeats_with_the_same_seed(self):
        q = "Որտե՞ղ է գտնվում Երևանի պետական համալսարանը"
        self.assertEqual(typed("hy", q, random.Random(4)), typed("hy", q, random.Random(4)))
        self.assertGreater(len({typed("hy", q, random.Random(i)) for i in range(20)}), 5)

    def test_a_new_language_needs_only_a_table(self):
        TABLES["tg"] = {"қ": ["к"], "ҳ": ["х", "h"]}
        self.assertEqual(typed("tg", "Қалъаи Ҳисор"), "Калъаи Хисор")
        del TABLES["tg"]

    def test_a_language_without_a_table_is_left_alone(self):
        self.assertEqual(typed("tg", "Регистон дар кадом шаҳр аст", random.Random(1)), "Регистон дар кадом шаҳр аст")
        self.assertIsNone(back("tg", "Регистон"))


if __name__ == "__main__":
    unittest.main()
