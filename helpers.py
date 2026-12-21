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


stopwords = {
    # articles
    "a", "an", "the",
    # pronouns
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "this", "that",
    "these", "those",
    # be / have / do (auxiliary verbs)
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    # prepositions
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about",
    "as", "into", "over", "under", "than",
    # conjunctions
    "and", "or", "but", "if", "so", "then",
    # question words
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    # other fillers
    "there", "here", "also", "very", "just",
    # extras
    "and", "or", "s"
}


def rr(results, answer):
    # Normalize the answer the same way the results were cleaned
    for char in [",", ".", ":", ";", "?", "(", ")", "*", '"']:
        answer = answer.lower().replace(char, "").replace("'", " ").replace("’", " ").replace("‘", " ").replace("-", " ").replace("–", " ").replace("—", " ").replace("/", " ").replace("\\", " ").replace("_", " ").replace("&", " ").replace("+", " ")
    answer_words = []
    for word in answer.split():
        if word not in stopwords:
            answer_words.append(word)
    count = len(answer_words)
    if count == 0:
        return []

    # Checking how many of the answer words each result has
    ranking = []
    for n in range(len(results)):
        result_words = results[n][1][0].split()
        num = 0
        for word in answer_words:
            if word in result_words:
                num += 1
        ranking.append((f"rank {n+1}", results[n][0], num/count))

    return ranking


def fact_mrr(q_and_a_items, sbert, collection, threshold=0.5):
    total = 0
    count = 0
    for item in q_and_a_items:
        question = item[1]
        answer = item[2]

        # Retrieving the top 5 results for the question
        embedding = sbert.encode(question)
        similarity = collection.query(query_embeddings = embedding, n_results = 5)

        # Cleaning the results the same way as in the query cell
        results = []
        for n in range(len(similarity["documents"][0])):
            doc = similarity["documents"][0][n]
            for char in [",", ".", ":", ";", "?", "(", ")", "*", '"']:
                doc = doc.lower().replace(char, "").replace("'", " ").replace("’", " ").replace("‘", " ").replace("-", " ").replace("–", " ").replace("—", " ").replace("/", " ").replace("\\", " ").replace("_", " ").replace("&", " ").replace("+", " ")
            text = ""
            for word in doc.split():
                if word not in stopwords:
                    text += " " + word
            results.append((similarity["ids"][0][n], [text.strip()]))

        # Scoring the results against the answer
        ranking = rr(results, answer)
        if ranking == []:
            continue # the answer was only stopwords so there's nothing to check

        # The reciprocal rank is 1 over the rank of the first relevant result, 0 if none is relevant
        count += 1
        for n in range(len(ranking)):
            if ranking[n][2] >= threshold:
                total += 1 / (n + 1)
                break

    return total / count


def yes_no_rr(similarity, question, ollama):
    ranking = []
    for n in range(len(similarity["documents"][0])):
        item = similarity["documents"][0][n]

        # Asking the model 5 times because it doesn't always give the same answer
        tries = []
        for _ in range(5):
            response = ollama.responses.create(model = "llama3.2", input = f"You are a serious and very useful SENTENCE grader. You can read a document and find out if it contains relevant information to properly and correctly answer the question {question}. If the SENTENCE {item} has enough information to answer the question correctly and precisely, return ONLY the NUMBER 1, otherwise return ONLY the NUMBER 0. NOTHING ELSE. I DO NOT WANT TO KNOW IF YOU'RE READY TO GRADE OR NOT. PUT SIMPLY, CAN THE SENTENCE ANSWER THIS QUESTION PRECISELY, IF YES RETURN NUMBER 1, IF NOT RETURN NUMBER 0")
            tries.append(response.output_text.replace(".", "").strip())

        # Counting the 1's and 0's, anything else the model says is ignored
        ones = 0
        zeros = 0
        for text in tries:
            if "1" in text and "0" not in text:
                ones += 1
            if "0" in text and "1" not in text:
                zeros += 1

        # The value that appears the most wins, a tie counts as 0
        if ones > zeros:
            ranking.append((f"rank {n+1}", similarity["ids"][0][n], 1))
        else:
            ranking.append((f"rank {n+1}", similarity["ids"][0][n], 0))

    return ranking
 

def yes_no_mrr(questions, sbert, collection, ollama, threshold=1):
    total = 0
    count = 0
    for item in questions:
        question = item[1]

        # Retrieving the top 5 results for the question
        embedding = sbert.encode(question)
        similarity = collection.query(query_embeddings = embedding, n_results = 5)

        # Letting the model grade each result, 1 if it can answer the question and 0 if not
        ranking = yes_no_rr(similarity, question, ollama)

        # The reciprocal rank is 1 over the rank of the first relevant result, 0 if none is relevant
        count += 1
        for n in range(len(ranking)):
            if ranking[n][2] >= threshold:
                total += 1 / (n + 1)
                break

    return total / count
