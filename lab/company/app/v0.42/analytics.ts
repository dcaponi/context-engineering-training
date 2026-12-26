import { queue } from './transport';
import { APP_VERSION } from './version';

type Fields = { level?: number; item?: string };

// Every event goes through here. The warehouse table is `events`. Times are UTC.
export function track(name: string, fields: Fields = {}) {
  queue.push({ name, app_version: APP_VERSION, ts: Date.now(), ...fields });
}
