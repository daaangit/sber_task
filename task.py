import json
import os
import argparse
from collections import Counter, defaultdict
from statistics import mean, median
import matplotlib.pyplot as plt


def load_sessions(path):
    sessions = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                session = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Problem with JSON on line {line_number}: {error}")

            if not isinstance(session, list):
                raise ValueError(f"Line {line_number}: expected list")

            if len(session) < 3:
                raise ValueError(f"Line {line_number}: session is too short")

            if not all(isinstance(item, int) for item in session):
                raise ValueError(f"Line {line_number}: item ids should be integers")

            sessions.append(session)

    if not sessions:
        raise ValueError("No sessions found")

    return sessions


def train_test_split(sessions):
    train_sessions = [session[:-1] for session in sessions]
    test_targets = [session[-1] for session in sessions]

    return train_sessions, test_targets


def collect_item_counts(sessions):
    counter = Counter()

    for session in sessions:
        counter.update(session)

    return counter


def save_basic_eda_plots(sessions, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    lengths = [len(session) for session in sessions]
    item_counts = collect_item_counts(sessions)

    # overall session length
    plt.figure(figsize=(8, 4))
    plt.hist(lengths, bins=30)
    plt.title("Distribution of session lengths")
    plt.xlabel("Session length")
    plt.ylabel("Number of sessions")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "session_lengths.png"))
    plt.close()

    top_items = item_counts.most_common(30)
    item_ids = [str(item) for item, _ in top_items]
    counts = [count for _, count in top_items]

    plt.figure(figsize=(12, 4))
    plt.bar(item_ids, counts)
    plt.title("Top-30 most frequent items")
    plt.xlabel("Item ID")
    plt.ylabel("Frequency")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "top_items.png"))
    plt.close()


def print_eda(sessions):
    lengths = [len(session) for session in sessions]
    item_counts = collect_item_counts(sessions)
    total_views = sum(lengths)

    print("=" * 80)
    print("DATA ANALYSIS")
    print("=" * 80)
    print(f"Number of sessions: {len(sessions)}")
    print(f"Number of item views: {total_views}")
    print(f"Number of unique items: {len(item_counts)}")
    print(f"Min session length: {min(lengths)}")
    print(f"Max session length: {max(lengths)}")
    print(f"Mean session length: {mean(lengths):.3f}")
    print(f"Median session length: {median(lengths):.3f}")

    print()
    print("Top-10 most frequent items:")
    for item, count in item_counts.most_common(10):
        share = count / total_views
        print(f"  item={item:<8} count={count:<8} share={share:.4f}")

    print()
    print("Short comment:")
    print(
        "  First i check basic dataset properties . This is useful because if some "
        "items are much more frequently than others than a simple popularity model can "
        "already give decent results"
    )


def build_transition_graph(train_sessions):

    transitions = defaultdict(Counter)

    for session in train_sessions:
        for current_item, next_item in zip(session, session[1:]):
            transitions[current_item][next_item] += 1

    return transitions


def build_pair_transition_graph(train_sessions):

    pair_transitions = defaultdict(Counter)

    for session in train_sessions:
        if len(session) < 3:
            continue

        for i in range(len(session) - 2):
            pair = (session[i], session[i + 1])
            next_item = session[i + 2]
            pair_transitions[pair][next_item] += 1

    return pair_transitions


def get_popular_items(train_sessions):
    item_counts = collect_item_counts(train_sessions)
    return [item for item, _ in item_counts.most_common()]


def unique_extend(result, candidates, forbidden_items, k):
    forbidden = set(forbidden_items)

    for item in candidates:
        if item in forbidden:
            continue

        if item in result:
            continue

        result.append(item)

        if len(result) == k:
            break

    return result


def recommend_popular(session, popular_items, k=10):
    last_item = session[-1]
    result = []

    unique_extend(
        result=result,
        candidates=popular_items,
        forbidden_items={last_item},
        k=k
    )

    return result


def recommend_transition(session, transitions, popular_items, k=10):

    last_item = session[-1]
    result = []

    if last_item in transitions:
        transition_candidates = [
            item
            for item, _ in transitions[last_item].most_common()
        ]

        unique_extend(
            result=result,
            candidates=transition_candidates,
            forbidden_items={last_item},
            k=k
        )


    unique_extend(
        result=result,
        candidates=popular_items,
        forbidden_items={last_item},
        k=k
    )

    return result


def recommend_smoothed_transition(
    session,
    transitions,
    global_item_counts,
    popular_items,
    alpha=0.15,
    k=10
):

    last_item = session[-1]
    result = []

    scores = Counter()

    if last_item in transitions:
        local_counter = transitions[last_item]
        local_total = sum(local_counter.values())

        for item, count in local_counter.items():
            if item != last_item:
                scores[item] += (1.0 - alpha) * (count / local_total)

    global_total = sum(global_item_counts.values())

    for item, count in global_item_counts.items():
        if item != last_item:
            scores[item] += alpha * (count / global_total)

    ranked_items = [
        item
        for item, _ in scores.most_common()
    ]

    unique_extend(
        result=result,
        candidates=ranked_items,
        forbidden_items={last_item},
        k=k
    )

    unique_extend(
        result=result,
        candidates=popular_items,
        forbidden_items={last_item},
        k=k
    )

    return result


def recommend_pair_transition(
    session,
    pair_transitions,
    transitions,
    popular_items,
    min_pair_count=2,
    k=10
):
    result = []
    last_item = session[-1]

    if len(session) >= 2:
        pair = (session[-2], session[-1])

        if pair in pair_transitions:
            pair_total = sum(pair_transitions[pair].values())

            if pair_total >= min_pair_count:
                pair_candidates = [
                    item
                    for item, _ in pair_transitions[pair].most_common()
                ]

                unique_extend(
                    result=result,
                    candidates=pair_candidates,
                    forbidden_items={last_item},
                    k=k
                )

    if len(result) < k:
        transition_recs = recommend_transition(
            session=session,
            transitions=transitions,
            popular_items=popular_items,
            k=k
        )

        unique_extend(
            result=result,
            candidates=transition_recs,
            forbidden_items={last_item},
            k=k
        )

    unique_extend(
        result=result,
        candidates=popular_items,
        forbidden_items={last_item},
        k=k
    )

    return result


def make_recommendations(train_sessions, recommender):
    recommendations = []

    for session in train_sessions:
        recommendations.append(recommender(session))

    return recommendations


def hit_at_k(recommendations, true_items, k=10):
    if len(recommendations) != len(true_items):
        raise ValueError("Different number of predictions and true answers")

    hits = 0

    for recs, true_item in zip(recommendations, true_items):
        if true_item in recs[:k]:
            hits += 1

    return hits / len(true_items)


def analyze_transition_graph(transitions, train_sessions):
    out_degrees = [len(counter) for counter in transitions.values()]
    transition_counts = [
        sum(counter.values())
        for counter in transitions.values()
    ]

    known_last_items = 0

    for session in train_sessions:
        if session[-1] in transitions:
            known_last_items += 1

    print()
    print()
    print("TRANSITION GRAPH ANALYSIS")
    print()
    print(f"Items with outgoing transitions: {len(transitions)}")
    print(f"Train sessions with known last item: {known_last_items}")
    print(f"Known last item share: {known_last_items / len(train_sessions):.4f}")

    if out_degrees:
        print(f"Mean number of next-item candidates: {mean(out_degrees):.3f}")
        print(f"Median number of next-item candidates: {median(out_degrees):.3f}")
        print(f"Max number of next-item candidates: {max(out_degrees)}")

    if transition_counts:
        print(f"Mean outgoing transition count: {mean(transition_counts):.3f}")
        print(f"Median outgoing transition count: {median(transition_counts):.3f}")
        print(f"Max outgoing transition count: {max(transition_counts)}")


def save_transition_plots(transitions, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    out_degrees = [len(counter) for counter in transitions.values()]
    transition_counts = [sum(counter.values()) for counter in transitions.values()]

    if out_degrees:
        plt.figure(figsize=(8, 4))
        plt.hist(out_degrees, bins=30)
        plt.title("Distribution of outgoing item degrees")
        plt.xlabel("Number of different next items")
        plt.ylabel("Number of items")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "out_degrees.png"))
        plt.close()

    if transition_counts:
        plt.figure(figsize=(8, 4))
        plt.hist(transition_counts, bins=30)
        plt.title("Distribution of outgoing transition counts")
        plt.xlabel("Number of outgoing transitions")
        plt.ylabel("Number of items")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "transition_counts.png"))
        plt.close()


def print_model_comparison(results):
    print()
    print("=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    best_name = None
    best_score = -1.0

    for name, score in results:
        print(f"{name:<35} Hit@10 = {score:.6f}")

        if score > best_score:
            best_name = name
            best_score = score

    print()
    print(f"Best model: {best_name} with Hit@10 = {best_score:.6f}")

    baseline_score = results[0][1]

    print()
    print("Short comment:")
    if best_score > baseline_score:
        print(
            "  The models with session context work better than just popularity. "
            "So the order of items in a session is actually usefu l here."
        )
    elif best_score == baseline_score:
        print(
            "  The best result is the same as the popularity baseline. Probably the "
            "most popular items are very strong in this dataset"
        )
    else:
        print(
            "  The popularity baseline is better. This is not ideal, but it still gives "
            "useful information: simple transition statistics may be too noisy here"
        )


def print_examples(train_sessions, test_targets, model_recommendations, n=5):
    print()
    print("=" * 80)
    print("EXAMPLES")
    print("=" * 80)

    examples_printed = 0

    for session, target, recs in zip(train_sessions, test_targets, model_recommendations):
        hit = target in recs[:10]

        print(f"History: {session}")
        print(f"True next item: {target}")
        print(f"Recommendations: {recs[:10]}")
        print(f"Hit@10: {hit}")
        print()

        examples_printed += 1

        if examples_printed == n:
            break


def main():
    parser = argparse.ArgumentParser(
        description="Next-item recommendation challenge solution"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="sessions.jsonl",
        help="Path to sessions.jsonl"
    )

    parser.add_argument(
        "--plots",
        type=str,
        default="plots",
        help="Directory for saved plots"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of recommendations"
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.15,
        help="Popularity smoothing weight"
    )

    args = parser.parse_args()

    sessions = load_sessions(args.data)

    print_eda(sessions)
    save_basic_eda_plots(sessions, args.plots)

    train_sessions, test_targets = train_test_split(sessions)

    transitions = build_transition_graph(train_sessions)
    pair_transitions = build_pair_transition_graph(train_sessions)
    popular_items = get_popular_items(train_sessions)
    global_item_counts = collect_item_counts(train_sessions)

    analyze_transition_graph(transitions, train_sessions)
    save_transition_plots(transitions, args.plots)

    popular_recs = make_recommendations(
        train_sessions,
        lambda session: recommend_popular(
            session=session,
            popular_items=popular_items,
            k=args.k
        )
    )

    transition_recs = make_recommendations(
        train_sessions,
        lambda session: recommend_transition(
            session=session,
            transitions=transitions,
            popular_items=popular_items,
            k=args.k
        )
    )

    smoothed_recs = make_recommendations(
        train_sessions,
        lambda session: recommend_smoothed_transition(
            session=session,
            transitions=transitions,
            global_item_counts=global_item_counts,
            popular_items=popular_items,
            alpha=args.alpha,
            k=args.k
        )
    )

    pair_recs = make_recommendations(
        train_sessions,
        lambda session: recommend_pair_transition(
            session=session,
            pair_transitions=pair_transitions,
            transitions=transitions,
            popular_items=popular_items,
            min_pair_count=2,
            k=args.k
        )
    )

    results = [
        ("Popular baseline", hit_at_k(popular_recs, test_targets, k=args.k)),
        ("Transition model", hit_at_k(transition_recs, test_targets, k=args.k)),
        ("Smoothed transition model", hit_at_k(smoothed_recs, test_targets, k=args.k)),
        ("Pair transition model", hit_at_k(pair_recs, test_targets, k=args.k)),
    ]

    print_model_comparison(results)
    print_examples(train_sessions, test_targets, pair_recs, n=5)

    print("=" * 80)
    print("SAVED FILES")
    print("=" * 80)
    print(f"Plots were saved to: {args.plots}")
    print()
    print("Final note:")
    print(
        "  I started with a simple popularity baseline and then added models based "
        "on item transitions. This makes the comparison more fair, because it shows "
        "whether session order gives extra information compared to just recommending "
        "popular items"
    )


if __name__ == "__main__":
    main()