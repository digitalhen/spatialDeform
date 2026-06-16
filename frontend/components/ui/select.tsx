"use client";

import React, { useEffect, useState } from "react";
import { AnimatePresence, motion, MotionConfig } from "framer-motion";
import { ChevronDownIcon, X } from "lucide-react";

export type TSelectData = {
  id: string;
  label: string;
  value: string;
  description?: string;
  icon?: string;
  disabled?: boolean;
  custom?: React.ReactNode;
};

type SelectProps = {
  data?: TSelectData[];
  onChange?: (value: string) => void;
  defaultValue?: string;
  value?: string;
};

const Select = ({ data, defaultValue, value, onChange }: SelectProps) => {
  const [open, setOpen] = React.useState(false);
  const ref = React.useRef<HTMLDivElement>(null);
  const [selected, setSelected] = useState<TSelectData | undefined>(undefined);

  useEffect(() => {
    const target = value ?? defaultValue;
    if (target) {
      const item = data?.find((i) => i.value === target);
      if (item) setSelected(item);
    } else {
      setSelected(data?.[0]);
    }
  }, [defaultValue, value, data]);

  const onSelect = (nextValue: string) => {
    const item = data?.find((i) => i.value === nextValue);
    if (!item) return;
    setSelected(item);
    setOpen(false);
    onChange?.(nextValue);
  };

  return (
    <MotionConfig
      transition={{
        type: "spring",
        stiffness: 300,
        damping: 25,
      }}
    >
      <motion.div className="flex items-center justify-center">
        <AnimatePresence mode="popLayout">
          {!open ? (
            <motion.button
              type="button"
              whileTap={{ scale: 0.95 }}
              animate={{ borderRadius: 30 }}
              layout
              layoutId="dropdown"
              onClick={() => setOpen(true)}
              className="flex min-w-[280px] items-center gap-3 overflow-hidden rounded-[30px] border border-input bg-background px-4 py-2.5 text-left shadow-sm"
            >
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-input text-base">
                {selected?.icon}
              </span>
              <span className="flex min-w-0 flex-1 flex-col">
                <span className="truncate text-sm font-semibold text-foreground">{selected?.label}</span>
                {selected?.description ? (
                  <span className="truncate text-xs text-muted-foreground">{selected.description}</span>
                ) : null}
              </span>
              <ChevronDownIcon className="h-4 w-4 shrink-0 text-muted-foreground" />
            </motion.button>
          ) : (
            <motion.div
              layout
              animate={{ borderRadius: 20 }}
              layoutId="dropdown"
              className="w-[min(400px,calc(100vw-3rem))] overflow-hidden rounded-[20px] border border-input bg-background py-2 shadow-md"
              ref={ref}
            >
              <Head setOpen={setOpen} />
              {data?.map((item, index) => (
                <SelectItem
                  order={index}
                  noDescription={false}
                  key={item.id}
                  item={item}
                  onChange={onSelect}
                />
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>
    </MotionConfig>
  );
};

export default Select;

const Head = ({ setOpen }: { setOpen: (open: boolean) => void }) => {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ delay: 0.1 }}
      layout
      className="flex items-center justify-between p-4 pb-2"
    >
      <motion.strong layout className="text-foreground">
        Select temporal bucket
      </motion.strong>
      <button
        type="button"
        onClick={() => setOpen(false)}
        className="flex h-6 w-6 items-center justify-center rounded-full bg-secondary text-secondary-foreground"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </motion.div>
  );
};

type SelectItemProps = {
  item?: TSelectData;
  noDescription?: boolean;
  order?: number;
  onChange?: (value: string) => void;
};

const SelectItem = ({ item, noDescription = true, order = 0, onChange }: SelectItemProps) => {
  if (!item) return null;

  return (
    <motion.button
      type="button"
      initial={{ opacity: 0, y: 10 }}
      animate={{
        opacity: 1,
        y: 0,
        transition: { delay: order * 0.06, duration: 0.35 },
      }}
      exit={{
        opacity: 0,
        y: 10,
        transition: { delay: order * 0.04 },
      }}
      className={`group flex w-full cursor-pointer items-center justify-between gap-2 p-4 py-2 text-left hover:bg-accent hover:text-accent-foreground ${
        noDescription && "!p-2"
      }`}
      onClick={() => onChange?.(item.value)}
    >
      <motion.div
        layout
        layoutId={`icon-${item.id}`}
        className="flex h-10 w-10 items-center justify-center rounded-full border border-input text-base"
      >
        {item.icon}
      </motion.div>
      <motion.div layout className="flex w-56 flex-col">
        <motion.strong layoutId={`label-${item.id}`} className="text-sm font-semibold text-foreground">
          {item.label}
        </motion.strong>
        {!noDescription && item.description ? (
          <motion.span layout className="text-xs text-muted-foreground">
            {item.description}
          </motion.span>
        ) : null}
      </motion.div>
      {item.custom ? (
        <motion.div layout className="flex items-center justify-center gap-2 pr-3">
          {item.custom}
        </motion.div>
      ) : null}
    </motion.button>
  );
};
