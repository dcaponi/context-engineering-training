const items: Record<string, number> = { skip: 0 };

export const inventory = {
  add(item: string, n: number) {
    items[item] = (items[item] ?? 0) + n;
  },
  use(item: string) {
    if (!items[item]) throw new Error(`no ${item} left`);
    items[item] -= 1;
  },
};
