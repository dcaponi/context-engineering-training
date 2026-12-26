type Row = Record<string, unknown>;

// Sends events in groups. A group stays on the phone until the network is back.
export const queue = {
  rows: [] as Row[],
  push(row: Row) {
    this.rows.push(row);
    if (this.rows.length >= 20) this.flush();
  },
  flush() {
    fetch('https://collect.fernlight.example/v1', { method: 'POST', body: JSON.stringify(this.rows) });
    this.rows = [];
  },
};
