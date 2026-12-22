import random
import math
import chromadb

chars = [",", ".", ":", ";", "?", "(", ")", "*", '"', "'", "’", "‘", "-", "–", "—", "/", "\\", "_", "&", "+"]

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

def results(query, sbert, collection):
    # Retrieving the top 5 results for the question
    embedding = sbert.encode(query)
    similarity = collection.query(query_embeddings = embedding, n_results = 5)

    cleaned_doc = []
    splitted_items = []
    cleaned_stopped = []
    for item in similarity["documents"][0]:
        for char in chars:
            item = item.lower().replace(char, " ")
        cleaned_doc.append([item])

    for item in cleaned_doc:
        splitted_items.append(item[0].split())

    # Taking out the stopwords
    for item in splitted_items:
        text = ""
        for word in item:
            if word not in stopwords:
                text += " " + word
        cleaned_stopped.append([text.strip()])

    results = [items for items in zip(similarity["ids"][0], cleaned_stopped)]
    return results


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


def rr(results, evidence):
    # [OR] means each sentence is enough on its own, so they are checked one by one
    # [AND] means all of them are needed, so they stay together
    proofs = []
    for proof in evidence.replace("[AND]", " ").split("[OR]"):
        # Normalize the evidence the same way the results were cleaned
        # Every sign becomes a space and not nothing, so joined words like self-educated split in two
        for char in chars:
            proof = proof.lower().replace(char, " ")
        proof_words = []

        for word in proof.split():
            if word not in stopwords:
                proof_words.append(word)

        if len(proof_words) > 0:
            proofs.append(proof_words)

    if proofs == []:
        print("There is no evidence for this question")
        return []

    # Checking how many of the evidence words each result has, the best sentence counts
    ranking = []
    for n in range(len(results)):
        result_words = results[n][1][0].split()
        best = 0.0
        for proof_words in proofs:
            num = 0
            for word in proof_words:
                if word in result_words:
                    num += 1
            if num/len(proof_words) > best:
                best = num/len(proof_words)
        ranking.append((f"rank {n+1}", results[n][0], best))

    return ranking


def mrr(q_and_a_items, sbert, collection, threshold=0.5):
    total = 0
    count = 0
    for item in q_and_a_items:
        question = item[1]
        evidence = item[2]

        # Getting the top 5 results for the question, already cleaned
        top5 = results(question, sbert, collection)

        # Scoring the results against the evidence
        ranking = rr(top5, evidence)
        if ranking == []:
            continue # there's no evidence so there's nothing to check

        # The reciprocal rank is 1 over the rank of the first relevant result, 0 if none is relevant
        count += 1
        for n in range(len(ranking)):
            if ranking[n][2] >= threshold:
                total += 1 / (n + 1)
                break

    return total / count

def dcg(results, evidence, threshold=0.5):
    # Getting the relevance of each result from rr
    ranking = rr(results, evidence)
    if ranking == []:
        return None # there's no evidence so there's nothing to check

    # A result with less than half of the evidence only shares a few words with it, so it counts as 0
    relevances = []
    for item in ranking:
        if item[2] >= threshold:
            relevances.append(item[2])
        else:
            relevances.append(0)

    # DCG, each relevance is divided by log2 of its rank + 1 so lower ranks count less
    dcg = 0
    for n in range(len(relevances)):
        dcg += relevances[n] / math.log2(n + 2)

    # IDCG, the same thing but with the results in the best possible order
    best_order = sorted(relevances, reverse=True)
    idcg = 0
    for n in range(len(best_order)):
        idcg += best_order[n] / math.log2(n + 2)

    # None of the results had the evidence
    if idcg == 0:
        return 0

    return dcg / idcg

def ndcg(q_and_a_items, sbert, collection, threshold=0.5):
    total = 0
    count = 0
    for item in q_and_a_items:
        question = item[1]
        evidence = item[2]

        # Getting the top 5 results for the question, already cleaned
        top5 = results(question, sbert, collection)

        # Getting the ndcg of the question
        score = dcg(top5, evidence, threshold)
        if score == None:
            continue # there's no evidence so there's nothing to check

        total += score
        count += 1

    return total / count


def ef_search_experiment(ef_values, q_and_a_items, sbert, chroma_client, path="the_bank", name="za-collection"):
    scores = []
    for ef in ef_values:
        # Changing only the ef_search, the database is not built again
        collection = chroma_client.get_collection(name)
        collection.modify(configuration={"hnsw": {"ef_search": ef}})

        # Chroma only uses the new value after the database is opened again
        chroma_client.clear_system_cache()
        chroma_client = chromadb.PersistentClient(path=path)
        collection = chroma_client.get_collection(name)

        # Same questions and same scoring as the baseline
        scores.append({
            "ef_search": ef,
            "MRR": mrr(q_and_a_items, sbert, collection),
            "nDCG": ndcg(q_and_a_items, sbert, collection)
        })
        print("ef_search", ef, "is done")

    # Putting the default back
    collection.modify(configuration={"hnsw": {"ef_search": 100}})

    return scores
