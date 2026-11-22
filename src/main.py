from boon import Demo, plot

# Determine tick rate (i.e., How granular is the model? Every 1 s or every
# 30 s?) Note that doing this way means we should in theory randomize the phase
# of event slicing. In essence, pick the starting offset between 0 and X s, and
# look at the match status every X s from there.
TICK = 60

def main() -> None:
    # 1. Get match IDs for data analysis (none -> match id)
    # -> Must filter on high skill rating, last patch

    # 2. Bulk get demo data (id -> demo data)
    # -> Must determine schema/query

    # 3. Create dataset (demo data -> important values)
    # -> Must determine how to extract data from demo

    # 4. Create analysis pipeline (values -> results)
    # -> Must determine statistical models
    # -> Input: slice of match
    # -> Output: win %

    return

if __name__ == "__main__":
    main()
