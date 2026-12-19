import random
import math


def random_id_generator():
    alphabets = ["A", "a", "B", "b", "C", "c", "D", "d", "E", "e", "F", "f", "G", "g", "H", "h", "I", "i", "J", "j", "K", "k", "L", "l", "M", "m", "N", "n", "O", "o", "P", "p", "Q", "q", "R", "r", "S", "s", "T", "t", "U", "u", "V", "v", "W", "w", "X", "x", "Y", "y", "Z", "z"]
    alpha = random.choices(alphabets, k=8)
    alpha_str = ""
    for i in alpha:
        alpha_str += i
    numeric = math.ceil(random.random() * 1000000000)
    # print(numeric)
    id = alpha_str + str(numeric)
    return id