from crewrag.graph_store import GraphStore, entities


def test_entities_skip_question_words():
    assert entities("Who leads Project Atlas?") == {"Project Atlas"}


def test_graph_search_reaches_second_hop():
    store = GraphStore(collection="g")
    store.add("Asha leads Atlas and reports weekly.", "a")
    store.add("Atlas stores records in Postgres.", "b")
    for i in range(20):
        store.add(f"Unrelated note {i} about which database the office work uses.", f"n{i}")
    texts = [h["text"] for h in store.search("Which database is used by the work Asha leads?", k=2)]
    assert "Atlas stores records in Postgres." in texts
